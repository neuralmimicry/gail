//! Personal-trading-only data: the policy and its enforcement.
//!
//! Data from the venues in [`RESTRICTED_VENUES`] is licensed for the operator's
//! own trading only (policy of 2026-12-30). Market data read from them, account
//! state held there, and everything derived from either (rows, features,
//! datasets, manifests, challenge sets, model weights, evaluation reports)
//! carries [`PERSONAL_TRADING_ONLY`]. Such an artefact is used for the
//! operator's own trading and nothing else: it is not published, shared,
//! exported or used to answer anybody else.
//!
//! Every check here fails closed. An unknown restriction is a restriction, a
//! venue the policy does not name is held to the same one, and a model or
//! dataset in the trading domain that carries no tag counts as restricted.
//!
//! The mirror to the shared network is a deliberate exception: it replays
//! every exchange, trading included, as stimulus.

use crate::{
    errors::{GailError, Result},
    llm_ledger::LedgerInteraction,
};

/// The restriction tag every artefact carries.
pub const PERSONAL_TRADING_ONLY: &str = "personal_trading_only";
/// Date of the policy.
pub const POLICY_DATE: &str = "2026-12-30";
/// The policy, as recorded in every licence status.
pub const POLICY: &str = "data from these venues is licensed for the operator's own trading only";
/// Venues the policy names.
pub const RESTRICTED_VENUES: [&str; 2] = ["binance", "bitget"];

/// ELM tasks whose data and models belong to the operator's trading.
const TRADING_TASKS: [&str; 2] = ["quant_net_edge", "trading_advisory"];

/// On whose behalf an artefact is about to be used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Principal {
    /// The operator's own trading: Gail's in-process trading bridge, or a client
    /// named in `trading.admin_client_ids`.
    Operator,
    /// Anybody and anything else.
    Other,
}

/// Whether `exchange` is one of the venues the policy names, including their
/// regional or product variants (`binanceus`, `bitget_futures`).
pub fn is_restricted_venue(exchange: &str) -> bool {
    let exchange = exchange.trim().to_ascii_lowercase();
    RESTRICTED_VENUES
        .iter()
        .any(|venue| exchange.starts_with(venue))
}

/// The licence status to record for a venue's data.
pub fn venue_status(exchange: &str) -> String {
    if is_restricted_venue(exchange) {
        format!(
            "policy of {POLICY_DATE}: {POLICY}; never published, shared or used to serve others"
        )
    } else {
        format!("no policy for this venue; held to {PERSONAL_TRADING_ONLY} until there is one")
    }
}

/// The restriction an ELM dataset or model is under: its tag, or
/// [`PERSONAL_TRADING_ONLY`] when its task or domain is trading, whether or
/// not it says so.
pub fn effective_restriction<'a>(
    tag: Option<&'a str>,
    task_id: &str,
    domain_scope: &str,
) -> Option<&'a str> {
    tag.or_else(|| {
        (TRADING_TASKS.contains(&task_id) || domain_scope.trim().eq_ignore_ascii_case("trading"))
            .then_some(PERSONAL_TRADING_ONLY)
    })
}

/// The restriction on a recorded LLM exchange. A trading workflow or category
/// is restricted by name. Any other exchange is restricted by content: agents
/// that watch, plan or research trading quote the same prices, holdings and
/// orders under their own workflow names.
pub fn ledger_restriction(entry: &LedgerInteraction) -> Option<&'static str> {
    let named = is_trading_name(&entry.workflow)
        || entry
            .request_category
            .as_deref()
            .is_some_and(is_trading_name);
    let texts = [
        entry.system_prompt.as_deref(),
        Some(entry.prompt_text.as_str()),
        entry.response_text.as_deref(),
    ];
    (named || texts.into_iter().flatten().any(mentions_trading_data))
        .then_some(PERSONAL_TRADING_ONLY)
}

/// Lower-case text that venue data comes with: the trading bot and its order
/// pairs, and the holdings and market blocks of the advisory prompt.
const TRADING_TEXT: [&str; 5] = [
    "octobot",
    "/usdt",
    "total portfolio value",
    "24h_chg=",
    "quote_vol24h=",
];

/// Whether `text` mentions a restricted venue or carries trading data. A bare
/// mention counts: a needless exclusion costs one training row.
pub fn mentions_trading_data(text: &str) -> bool {
    let text = text.to_ascii_lowercase();
    RESTRICTED_VENUES
        .iter()
        .chain(&TRADING_TEXT)
        .any(|marker| text.contains(marker))
}

/// Workflow and request-category names whose ledger rows are personal trading
/// data. The trainer's SQL skips the same prefix, without reading the text.
pub fn is_trading_name(name: &str) -> bool {
    name.trim().to_ascii_lowercase().starts_with(TRADING_PREFIX)
}

/// Lower-case prefix of every trading workflow and request category.
pub const TRADING_PREFIX: &str = "trading";

/// Whether an artefact under `restriction` may be used for `principal`.
pub fn may_serve(restriction: Option<&str>, principal: Principal) -> bool {
    restriction.is_none() || principal == Principal::Operator
}

/// Refuse to let a restricted artefact leave the operator's private storage.
/// `path` names the publication, share or export being refused.
pub fn refuse_release(restriction: Option<&str>, path: &str) -> Result<()> {
    match restriction {
        None => Ok(()),
        Some(tag) => Err(GailError::invalid_config(format!(
            "refused {path}: the artefact is {tag} (policy of {POLICY_DATE})"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_policy_covers_both_venues_and_their_variants() {
        for venue in [
            "binance",
            "Bitget",
            " BINANCE ",
            "binanceus",
            "bitget_futures",
        ] {
            assert!(is_restricted_venue(venue), "{venue}");
            assert!(venue_status(venue).contains(POLICY_DATE), "{venue}");
        }
        assert!(!is_restricted_venue("kraken"));
        assert!(venue_status("kraken").contains(PERSONAL_TRADING_ONLY));
    }

    #[test]
    fn untagged_trading_artefacts_count_as_restricted() {
        let restricted = Some(PERSONAL_TRADING_ONLY);
        assert_eq!(
            effective_restriction(None, "quant_net_edge", "local"),
            restricted
        );
        assert_eq!(effective_restriction(None, "other", "Trading"), restricted);
        assert_eq!(effective_restriction(None, "cpu_demand", "capacity"), None);
        assert_eq!(
            effective_restriction(Some("something_else"), "cpu_demand", "capacity"),
            Some("something_else")
        );
    }

    #[test]
    fn only_the_operator_is_served_and_nothing_restricted_is_released() {
        let tag = Some(PERSONAL_TRADING_ONLY);
        assert!(may_serve(tag, Principal::Operator));
        assert!(!may_serve(tag, Principal::Other));
        assert!(!may_serve(Some("unknown_tag"), Principal::Other));
        assert!(may_serve(None, Principal::Other));
        assert!(refuse_release(None, "export").is_ok());
        let refusal = refuse_release(tag, "adapter publication")
            .unwrap_err()
            .to_string();
        assert!(refusal.contains("adapter publication") && refusal.contains(PERSONAL_TRADING_ONLY));
    }

    #[test]
    fn trading_exchanges_are_personal_data() {
        assert!(is_trading_name("trading"));
        assert!(is_trading_name(" Trading_advisory"));
        assert!(!is_trading_name("general"));
        for text in [
            "Top pairs on Binance today",
            "OctoBot reports 3 open orders",
            "ZEC/USDT momentum is negative",
            "Total portfolio value: $10.00",
            "rank=1: price=1.0, 24h_chg=2.0%",
        ] {
            assert!(mentions_trading_data(text), "{text}");
        }
        assert!(!mentions_trading_data("Plan the next release of the site"));
    }
}
