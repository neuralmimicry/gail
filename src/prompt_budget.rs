//! Deterministic LLM prompt budgeting.
//!
//! Provider context-window failures are deterministic and should be prevented
//! before an HTTP request consumes a queue slot.  This module keeps that policy
//! independent from provider transports so direct and orchestrated requests use
//! exactly the same compaction workflow.
//!
//! Compaction deliberately avoids a second LLM call: system instructions are
//! retained, the newest conversational turns are kept, and an explicit summary
//! records how much older history was omitted.  A single oversized message is
//! shortened in the middle so both its objective and most recent data survive.

use std::{collections::BTreeMap, ops::Range};

use serde_json::Value;

use crate::models::{ChatMessage, ContentPart, MessageContent, ProviderCompletionRequest};

const MIN_CONTEXT_WINDOW_TOKENS: usize = 1_024;
// Keep enough context for a real task when a provider advertises a 16,384
// token window.  The normal generation default remains 16,384 and is retained
// automatically for providers with a larger context window; smaller windows
// are capped after reserving this input budget.
const MIN_INPUT_BUDGET_TOKENS: usize = 2_048;
const COMPACTION_MARKER_BUDGET_CHARS: usize = 512;
const MIN_USER_QUERY_CHARS: usize = 64;

/// Observable details for a request that was changed to fit a context window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptCompactionReport {
    pub context_window_tokens: usize,
    pub input_budget_tokens: usize,
    pub estimated_tokens_before: usize,
    pub estimated_tokens_after: usize,
    pub omitted_messages: usize,
    pub omitted_chars: usize,
}

/// Compact a provider request in place when its estimated input would exceed
/// the configured context window.
///
/// `safety_margin_tokens` covers chat templates and provider-specific tokeniser
/// variance. `max_tokens` is also reserved, so generated output cannot push the
/// complete request beyond the model context window.
pub fn compact_provider_request(
    request: &mut ProviderCompletionRequest,
    context_window_tokens: usize,
    chars_per_token: usize,
    safety_margin_tokens: usize,
) -> Option<PromptCompactionReport> {
    let context_window_tokens = context_window_tokens.max(MIN_CONTEXT_WINDOW_TOKENS);
    let chars_per_token = chars_per_token.max(1);
    let requested_output_tokens = request.max_tokens.unwrap_or(16_384) as usize;
    let effective_safety_margin = safety_margin_tokens.min(context_window_tokens / 4);
    let available_input_tokens = context_window_tokens.saturating_sub(effective_safety_margin);
    let input_floor_tokens = MIN_INPUT_BUDGET_TOKENS.min(available_input_tokens).max(1);
    let maximum_output_tokens = context_window_tokens
        .saturating_sub(effective_safety_margin)
        .saturating_sub(input_floor_tokens)
        .max(1);
    let output_tokens = requested_output_tokens.min(maximum_output_tokens);
    if requested_output_tokens > maximum_output_tokens {
        request.max_tokens = Some(maximum_output_tokens.min(u32::MAX as usize) as u32);
    }
    let input_budget_tokens = context_window_tokens
        .saturating_sub(output_tokens)
        .saturating_sub(effective_safety_margin)
        .max(input_floor_tokens)
        .min(available_input_tokens.max(1));
    let input_budget_chars = input_budget_tokens.saturating_mul(chars_per_token);
    let before_chars = request_char_count(request);
    let estimated_tokens_before = estimate_tokens(before_chars, chars_per_token);
    if before_chars <= input_budget_chars {
        return None;
    }

    // System policy is more important than old conversation history, but it
    // must never evict the user task. Reserve room for the compaction marker
    // and a meaningful minimum user query before assigning the system share.
    let system_budget = input_budget_chars
        .saturating_sub(COMPACTION_MARKER_BUDGET_CHARS)
        .saturating_sub(MIN_USER_QUERY_CHARS)
        .min(input_budget_chars / 3);
    if let Some(system) = request.system.as_mut()
        && char_count(system) > system_budget
    {
        *system = truncate_middle(system, system_budget);
    }

    let retained_system_chars = request.system.as_deref().map(char_count).unwrap_or(0);
    let message_budget = input_budget_chars
        .saturating_sub(retained_system_chars)
        .saturating_sub(COMPACTION_MARKER_BUDGET_CHARS);

    let newest_user_index = request.messages.iter().rposition(|message| {
        message.role.eq_ignore_ascii_case("user") && !message.flattened_text().trim().is_empty()
    });
    let newest_user_message = newest_user_index.map(|index| request.messages[index].clone());
    // In a tool conversation the task is usually the oldest turn and the
    // tool results after it are the largest, so newest-first retention would
    // drop the task first. Keep the newest user turn there (shortened to at
    // most half the message budget) in its original position.
    let pinned_user = newest_user_index
        .filter(|_| request.messages.iter().any(ChatMessage::is_tool_exchange))
        .map(|index| {
            let message = &request.messages[index];
            let budget = message_char_count(message).min(message_budget / 2);
            (index, compact_message(message, budget))
        });
    let group_budget = message_budget.saturating_sub(
        pinned_user
            .as_ref()
            .map(|(_, message)| message_char_count(message))
            .unwrap_or(0),
    );
    // An assistant tool call and the tool results answering it are kept or
    // omitted together: providers reject a tool result without its call and
    // a call without its results.
    let mut retained_reversed: Vec<(usize, ChatMessage)> = Vec::new();
    let mut retained_chars = 0usize;
    let mut omitted_messages = Vec::new();
    for group in message_groups(&request.messages).into_iter().rev() {
        if pinned_user
            .as_ref()
            .is_some_and(|(index, _)| group.contains(index))
        {
            continue;
        }
        let messages = &request.messages[group.clone()];
        let group_chars = messages.iter().map(message_char_count).sum::<usize>();
        let remaining = group_budget.saturating_sub(retained_chars);
        if group_chars <= remaining {
            retained_reversed.extend(group.clone().zip(messages.iter().cloned()));
            retained_chars = retained_chars.saturating_add(group_chars);
        } else if retained_reversed.is_empty() && remaining > 0 {
            retained_reversed.extend(group.clone().zip(compact_group(messages, remaining)));
            retained_chars = group_budget;
        } else {
            omitted_messages.extend(messages.iter());
        }
    }
    retained_reversed.extend(pinned_user);
    retained_reversed.sort_by_key(|(index, _)| *index);
    let mut retained_reversed = retained_reversed
        .into_iter()
        .map(|(_, message)| message)
        .collect::<Vec<_>>();

    let omitted_chars = omitted_messages
        .iter()
        .map(|message| message_char_count(message))
        .sum::<usize>();
    let omitted_message_count = omitted_messages.len();
    if !omitted_messages.is_empty() {
        let marker = compaction_summary(&omitted_messages, omitted_chars, chars_per_token);
        retained_reversed.insert(
            0,
            ChatMessage {
                role: "system".to_string(),
                content: MessageContent::Text(truncate_middle(
                    &marker,
                    COMPACTION_MARKER_BUDGET_CHARS,
                )),
                ..ChatMessage::default()
            },
        );
    }
    drop(omitted_messages);
    request.messages = retained_reversed;

    // The provider chat templates require a user turn. Keep the newest user
    // query even when an unusually large system prompt and output reservation
    // consume the normal message budget. This may exceed the estimate by a
    // few characters, but is safer than dispatching a system-only prompt that
    // fails inside the model's Jinja chat template.
    if !request.messages.iter().any(|message| {
        message.role.eq_ignore_ascii_case("user") && !message.flattened_text().trim().is_empty()
    }) && let Some(user_message) = newest_user_message
    {
        request.messages.push(compact_message(
            &user_message,
            MIN_USER_QUERY_CHARS.min(message_budget.max(MIN_USER_QUERY_CHARS)),
        ));
    }

    // The marker and UTF-8-safe truncation can be slightly conservative. Apply
    // one final cap to the newest text message if required.
    let after_first_pass = request_char_count(request);
    if after_first_pass > input_budget_chars
        && let Some(last) = request.messages.last_mut()
    {
        let overflow = after_first_pass - input_budget_chars;
        let target = if last.role.eq_ignore_ascii_case("user") {
            MIN_USER_QUERY_CHARS
        } else {
            message_char_count(last).saturating_sub(overflow)
        };
        *last = compact_message(last, target);
    }

    let after_chars = request_char_count(request);
    Some(PromptCompactionReport {
        context_window_tokens,
        input_budget_tokens,
        estimated_tokens_before,
        estimated_tokens_after: estimate_tokens(after_chars, chars_per_token),
        omitted_messages: omitted_message_count,
        omitted_chars,
    })
}

fn request_char_count(request: &ProviderCompletionRequest) -> usize {
    // Native tool definitions are rendered into the prompt by the chat
    // template, so they count against the context window too.
    let tools_chars = request
        .extensions
        .tools()
        .map(|tools| char_count(&Value::Array(tools.clone()).to_string()))
        .unwrap_or(0);
    request.system.as_deref().map(char_count).unwrap_or(0)
        + tools_chars
        + request
            .messages
            .iter()
            .map(message_char_count)
            .sum::<usize>()
}

fn message_char_count(message: &ChatMessage) -> usize {
    char_count(&message.flattened_text()) + tool_call_char_count(message)
}

/// Characters of a message's tool calls. They are counted but never
/// shortened: truncated arguments are not a valid call.
fn tool_call_char_count(message: &ChatMessage) -> usize {
    message
        .tool_calls()
        .map(|calls| char_count(&Value::Array(calls.to_vec()).to_string()))
        .unwrap_or(0)
}

/// Messages that must be kept or dropped together: an assistant message
/// with tool calls plus the tool results that follow it. Every other message
/// is its own group.
fn message_groups(messages: &[ChatMessage]) -> Vec<Range<usize>> {
    let mut groups = Vec::new();
    let mut index = 0;
    while index < messages.len() {
        let start = index;
        index += 1;
        if messages[start].tool_calls().is_some() {
            while index < messages.len() && messages[index].role.eq_ignore_ascii_case("tool") {
                index += 1;
            }
        }
        groups.push(start..index);
    }
    groups
}

/// Shorten a group to `max_chars`, sharing the text budget in proportion to
/// each message's text. Tool calls are kept whole.
fn compact_group(messages: &[ChatMessage], max_chars: usize) -> Vec<ChatMessage> {
    if let [message] = messages {
        return vec![compact_message(message, max_chars)];
    }
    let fixed = messages.iter().map(tool_call_char_count).sum::<usize>();
    let text_total = messages
        .iter()
        .map(|message| char_count(&message.flattened_text()))
        .sum::<usize>()
        .max(1);
    let text_budget = max_chars.saturating_sub(fixed);
    messages
        .iter()
        .map(|message| {
            let text = char_count(&message.flattened_text());
            let share = text.saturating_mul(text_budget) / text_total;
            compact_message(message, share + tool_call_char_count(message))
        })
        .collect()
}

/// Shorten a message to `max_chars` in total; only its text is shortened.
fn compact_message(message: &ChatMessage, max_chars: usize) -> ChatMessage {
    let max_chars = max_chars.saturating_sub(tool_call_char_count(message));
    let content = match &message.content {
        MessageContent::Text(text) => MessageContent::Text(truncate_middle(text, max_chars)),
        MessageContent::Parts(parts) => {
            let mut remaining = max_chars;
            let compacted = parts
                .iter()
                .map(|part| match part {
                    ContentPart::Text { text } => {
                        let compacted = truncate_middle(text, remaining);
                        remaining = remaining.saturating_sub(char_count(&compacted));
                        ContentPart::Text { text: compacted }
                    }
                    // Image payloads are not converted or discarded here. Their
                    // token accounting is provider-specific and they may be the
                    // primary input to a vision request.
                    ContentPart::ImageUrl { image_url } => ContentPart::ImageUrl {
                        image_url: image_url.clone(),
                    },
                })
                .collect();
            MessageContent::Parts(compacted)
        }
    };
    ChatMessage {
        content,
        ..message.clone()
    }
}

fn compaction_summary(
    omitted: &[&ChatMessage],
    omitted_chars: usize,
    chars_per_token: usize,
) -> String {
    let mut roles = BTreeMap::<String, usize>::new();
    for message in omitted {
        *roles.entry(message.role.to_ascii_lowercase()).or_default() += 1;
    }
    let roles = roles
        .into_iter()
        .map(|(role, count)| format!("{role}:{count}"))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "[GAIL CONTEXT COMPACTION] {} older message(s) (~{} tokens) were omitted to fit the provider context window. Omitted roles: {}. System instructions and the newest context are retained; re-query source data when omitted detail is required.",
        omitted.len(),
        estimate_tokens(omitted_chars, chars_per_token),
        roles,
    )
}

fn estimate_tokens(chars: usize, chars_per_token: usize) -> usize {
    chars.div_ceil(chars_per_token.max(1))
}

fn char_count(value: &str) -> usize {
    value.chars().count()
}

fn truncate_middle(value: &str, max_chars: usize) -> String {
    let length = char_count(value);
    if length <= max_chars {
        return value.to_string();
    }
    if max_chars == 0 {
        return String::new();
    }
    const MARKER: &str = "\n…[middle omitted by Gail]…\n";
    let marker_chars = char_count(MARKER);
    if max_chars <= marker_chars + 2 {
        return value.chars().take(max_chars).collect();
    }
    let content_budget = max_chars - marker_chars;
    let head_chars = content_budget / 2;
    let tail_chars = content_budget - head_chars;
    let head = value.chars().take(head_chars).collect::<String>();
    let tail = value
        .chars()
        .rev()
        .take(tail_chars)
        .collect::<String>()
        .chars()
        .rev()
        .collect::<String>();
    format!("{head}{MARKER}{tail}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(messages: Vec<ChatMessage>) -> ProviderCompletionRequest {
        ProviderCompletionRequest {
            provider: "ollama".to_string(),
            model: Some("qwen".to_string()),
            api_key: None,
            access_token: None,
            base_url: None,
            messages,
            system: Some("follow the policy".to_string()),
            max_tokens: Some(128),
            temperature: None,
            timeout_seconds: None,
            reasoning_effort: None,
            request_category: None,
            workflow: None,
            role: None,
            min_model_size_b: None,
            strict_no_downgrade: None,
            source: None,
            request_profile: None,
            extensions: Default::default(),
        }
    }

    fn message(role: &str, value: impl Into<String>) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: MessageContent::Text(value.into()),
            ..ChatMessage::default()
        }
    }

    #[test]
    fn leaves_requests_within_budget_unchanged() {
        let mut request = request(vec![message("user", "short prompt")]);
        let original = request.messages[0].flattened_text();
        assert!(compact_provider_request(&mut request, 16_384, 4, 1_024).is_none());
        assert_eq!(request.messages[0].flattened_text(), original);
    }

    #[test]
    fn normal_generation_default_keeps_a_useful_input_budget() {
        let mut request = request(vec![message("user", "context ".repeat(2_000))]);
        request.max_tokens = None;
        let report = compact_provider_request(&mut request, 16_384, 3, 1_024)
            .expect("large prompt should be compacted");
        assert!(report.input_budget_tokens >= MIN_INPUT_BUDGET_TOKENS);
        assert_eq!(request.max_tokens, Some(13_312));
    }

    #[test]
    fn retains_newest_turns_and_summarises_omitted_history() {
        let mut request = request(vec![
            message("user", "old-user".repeat(900)),
            message("assistant", "old-assistant".repeat(900)),
            message("user", "LATEST OBJECTIVE"),
        ]);
        let report = compact_provider_request(&mut request, 1_024, 2, 256)
            .expect("oversized request should be compacted");
        let combined = request
            .messages
            .iter()
            .map(ChatMessage::flattened_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(combined.contains("GAIL CONTEXT COMPACTION"));
        assert!(combined.contains("LATEST OBJECTIVE"));
        assert!(report.omitted_messages >= 1);
        assert!(report.estimated_tokens_after <= report.input_budget_tokens + 1);
    }

    #[test]
    fn oversized_single_message_keeps_its_head_and_tail() {
        let content = format!("START{}END", "x".repeat(10_000));
        let mut request = request(vec![message("user", content)]);
        compact_provider_request(&mut request, 1_024, 2, 256)
            .expect("oversized request should be compacted");
        let compacted = request.messages.last().unwrap().flattened_text();
        assert!(compacted.starts_with("START"));
        assert!(compacted.ends_with("END"));
        assert!(compacted.contains("middle omitted by Gail"));
    }

    #[test]
    fn preserves_user_turn_when_system_prompt_consumes_compaction_budget() {
        let mut request = request(vec![message(
            "user",
            "The trading query must remain available to the model.",
        )]);
        request.system = Some("system policy ".repeat(2_000));
        request.max_tokens = Some(16_384);

        compact_provider_request(&mut request, 1_024, 1, 256)
            .expect("oversized system prompt should be compacted");

        assert!(request.messages.iter().any(|message| {
            message.role.eq_ignore_ascii_case("user") && !message.flattened_text().trim().is_empty()
        }));
    }
}
