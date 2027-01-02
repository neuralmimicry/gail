//! One order is one request: what each answer of OctoBot means, and that no
//! answer, and no missing one, makes Gail send the order again.

use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};

use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use wiremock::{Mock, MockServer, Request, ResponseTemplate, matchers::any};

use super::octobot::{LimitOrderRequest, OctobotOrderResult};
use super::*;

type Outcome = Result<OctobotOrderResult, OrderPlacementError>;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Meaning {
    Accepted,
    BelowMinimum,
    Refused,
    /// The order may exist.
    Unclear,
}

fn meaning(outcome: &Outcome) -> Meaning {
    match outcome {
        Ok(_) => Meaning::Accepted,
        Err(OrderPlacementError::BelowVenueMinimum(_)) => Meaning::BelowMinimum,
        Err(OrderPlacementError::Refused(_)) => Meaning::Refused,
        Err(OrderPlacementError::Failed(_)) => Meaning::Unclear,
    }
}

fn client(address: &str, timeout_seconds: f64) -> OctobotClient {
    OctobotClient::new(address, None, timeout_seconds)
}

/// What OctoBot may say, and what it means with a status of 4xx.
fn texts() -> Vec<(String, Meaning)> {
    let below = |checked_by: &str| {
        json!({"error": "Order of 0.005 AAA/USDT (cost 2.5) is below the minimal order size",
            "reason": "below_exchange_minimum", "checked_by": checked_by, "min_cost": 5.0})
    };
    let error = |text: &str| json!({ "error": text });
    let texts = [
        (below("octobot"), Meaning::BelowMinimum),
        (below("exchange"), Meaning::BelowMinimum),
        (
            json!({"error": "It would take liquidity", "reason": "post_only_would_take",
                "checked_by": "exchange"}),
            Meaning::Refused,
        ),
        (
            error("Unknown order_type 'stop'. Nothing was sent to the exchange"),
            Meaning::Refused,
        ),
        (
            error("Order quantity became non-positive after market adaptation for AAA/USDT"),
            Meaning::Refused,
        ),
        (json!({"status": "queued"}), Meaning::Refused),
        (json!({}), Meaning::Refused),
        (json!([]), Meaning::Refused),
        // The venue may have filled the order before OctoBot said this.
        (
            error("PortfolioNegativeValueError: the balance is not enough"),
            Meaning::Unclear,
        ),
        (
            json!({"message": "Trying to update AAA with -0.0115 but quantity was 0.0095918"}),
            Meaning::Unclear,
        ),
    ];
    let mut texts: Vec<_> = texts
        .into_iter()
        .map(|(body, meaning)| (body.to_string(), meaning))
        .collect();
    texts.push(("<h1>Not here</h1>".to_string(), Meaning::Refused));
    // No text at all proves nothing.
    texts.push((String::new(), Meaning::Unclear));
    texts
}

#[tokio::test]
async fn an_order_is_one_request_whatever_the_answer_is() {
    let server = MockServer::start().await;
    let answer = Arc::new(Mutex::new((200_u16, String::new())));
    let requests = Arc::new(Mutex::new(Vec::<(String, Value)>::new()));
    let (next, seen) = (answer.clone(), requests.clone());
    Mock::given(any())
        .respond_with(move |request: &Request| {
            let url = request.url.as_str().split_once("/api").unwrap().1;
            let line = format!("{} /api{url}", request.method);
            let body = request.body_json().unwrap_or_default();
            seen.lock().unwrap().push((line, body));
            let (status, body) = next.lock().unwrap().clone();
            ResponseTemplate::new(status).set_body_string(body)
        })
        .mount(&server)
        .await;
    // One client, as in service: no answer changes how the next order is sent.
    // Patient, so that a busy machine is not taken for a lost answer.
    let client = client(&server.uri(), 30.0);

    let statuses = [200, 201, 202, 300, 302, 304, 307, 308];
    for status in statuses.into_iter().chain(400..600) {
        for (text, refusal) in texts() {
            for side in ["buy", "sell"] {
                let case = format!("{side}, HTTP {status} {text}");
                *answer.lock().unwrap() = (status, text.clone());
                let outcome = client
                    .place_order_at("near", "AAA/USDT", side, 21.25, Some(100.0), Some(0.2))
                    .await;
                let expected = if (400..500).contains(&status) {
                    refusal
                } else {
                    Meaning::Unclear
                };
                assert_eq!(meaning(&outcome), expected, "{case}: {outcome:?}");
                let sent = std::mem::take(&mut *requests.lock().unwrap());
                assert_eq!(sent.len(), 1, "{case}: {sent:?}");
                assert_eq!(sent[0].0, "POST /api/orders?action=create_order", "{case}");
                assert_eq!(sent[0].1["side"], side, "{case}");
            }
        }
    }

    for status in [200, 201, 202] {
        for body in [
            json!({"id": "one", "status": "submitted"}),
            json!({"order_id": "one", "status": "accepted_unconfirmed", "price": null}),
            json!([{"id": "one"}]),
        ] {
            *answer.lock().unwrap() = (status, body.to_string());
            let order = client
                .place_order("near", "AAA/USDT", "sell", 21.25)
                .await
                .unwrap();
            assert_eq!(order.order_id, "one");
            assert_eq!(std::mem::take(&mut *requests.lock().unwrap()).len(), 1);
        }
    }
}

/// Reads one request to its end.
async fn read_request(stream: &mut TcpStream) -> bool {
    let mut read = Vec::new();
    let mut buffer = [0; 4096];
    loop {
        match stream.read(&mut buffer).await {
            Ok(0) | Err(_) => return false,
            Ok(length) => read.extend_from_slice(&buffer[..length]),
        }
        let text = String::from_utf8_lossy(&read).to_ascii_lowercase();
        let Some((head, body)) = text.split_once("\r\n\r\n") else {
            continue;
        };
        let length = head
            .split_once("content-length: ")
            .and_then(|(_, rest)| rest.lines().next()?.trim().parse().ok())
            .unwrap_or(0);
        if body.len() >= length {
            return true;
        }
    }
}

/// A server that answers each request with the next text and then closes the
/// connection, or keeps it open. It counts the requests.
pub(super) async fn serve(answers: Vec<(&'static str, bool)>) -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let count = Arc::new(AtomicUsize::new(0));
    let (requests, answers) = (count.clone(), Arc::new(answers));
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let (requests, answers) = (requests.clone(), answers.clone());
            tokio::spawn(async move {
                while read_request(&mut stream).await {
                    let number = requests.fetch_add(1, Ordering::SeqCst);
                    let (text, open) = answers.get(number).copied().unwrap_or(("", false));
                    let _ = stream.write_all(text.as_bytes()).await;
                    if !open {
                        return;
                    }
                }
            });
        }
    });
    (address, count)
}

const ELSEWHERE: &str = "HTTP/1.1 302 Found\r\nlocation: /elsewhere\r\ncontent-length: 0\r\n\r\n";
const ACCEPTED: &str = "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 12\r\n\r\n{\"id\":\"one\"}";

/// Answers that do not arrive whole: what happened, what came, and whether the
/// connection stays open.
const LOST: [(&str, &str, bool); 6] = [
    ("closed without an answer", "", false),
    ("no answer in time", "", true),
    ("cut in the head", "HTTP/1.1 200 OK\r\ncontent-", false),
    (
        "cut in the text of an acceptance",
        "HTTP/1.1 200 OK\r\ncontent-length: 12\r\n\r\n{\"id\"",
        false,
    ),
    (
        "cut in the text of a refusal",
        "HTTP/1.1 400 Bad Request\r\ncontent-length: 90\r\n\r\n{\"error\": \"Portfo",
        false,
    ),
    ("no HTTP", "hello\r\n\r\n", false),
];

#[tokio::test]
async fn an_order_whose_answer_is_lost_is_unclear_and_not_sent_again() {
    for (case, answer, open) in LOST {
        // On a new connection, and on one that carried an order before.
        for earlier in [0, 1] {
            let mut answers = vec![(ACCEPTED, true); earlier];
            answers.push((answer, open));
            let (address, requests) = serve(answers).await;
            let client = client(&address, if open { 2.0 } else { 30.0 });
            for _ in 0..earlier {
                let order = client.place_order("near", "AAA/USDT", "buy", 5.0).await;
                assert_eq!(meaning(&order), Meaning::Accepted, "{case}: {order:?}");
            }
            let order = client.place_order("near", "AAA/USDT", "sell", 5.0).await;
            assert_eq!(meaning(&order), Meaning::Unclear, "{case}: {order:?}");
            tokio::time::sleep(Duration::from_millis(100)).await;
            assert_eq!(requests.load(Ordering::SeqCst), earlier + 1, "{case}");
        }
    }
}

#[tokio::test]
async fn a_limit_order_whose_answer_is_lost_is_unclear_and_not_sent_again() {
    let order = LimitOrderRequest {
        exchange: "near".to_string(),
        symbol: "AAA/USDT".to_string(),
        side: "buy".to_string(),
        quantity: 2.0,
        price: 2.5,
        post_only: true,
    };
    for (case, answer, open) in LOST {
        let (address, requests) = serve(vec![(answer, open)]).await;
        let client = client(&address, if open { 2.0 } else { 30.0 });
        let placed = client.place_limit_order(&order).await;
        let unclear = matches!(placed, Err(octobot::LimitOrderError::Uncertain(_)));
        assert!(unclear, "{case}: {placed:?}");
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(requests.load(Ordering::SeqCst), 1, "{case}");
    }
}

/// An address that refuses every connection.
async fn nobody() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    format!("http://{}", listener.local_addr().unwrap())
}

/// An answer that sends the order elsewhere: back to the same route, to another
/// page, or to where nobody is. Whoever follows it gets an order id.
#[tokio::test]
async fn an_order_follows_no_redirect() {
    let server = MockServer::start().await;
    let redirect = Arc::new(Mutex::new((307_u16, String::new())));
    let requests = Arc::new(Mutex::new(Vec::<String>::new()));
    let (next, seen) = (redirect.clone(), requests.clone());
    Mock::given(any())
        .respond_with(move |request: &Request| {
            let mut seen = seen.lock().unwrap();
            seen.push(request.method.to_string());
            if seen.len() > 1 {
                return ResponseTemplate::new(200).set_body_json(json!({"id": "two"}));
            }
            let (status, location) = next.lock().unwrap().clone();
            ResponseTemplate::new(status).insert_header("location", location.as_str())
        })
        .mount(&server)
        .await;
    let client = client(&server.uri(), 30.0);
    let route = "/api/orders?action=create_order";
    let locations = [
        route.to_string(),
        format!("{}{route}", server.uri()),
        "/login".to_string(),
        format!("{}{route}", nobody().await),
    ];

    let mut wrong = Vec::new();
    let mut check = |case: String, unclear: bool, answer: String| {
        let sent = std::mem::take(&mut *requests.lock().unwrap());
        if !unclear || sent != ["POST"] {
            wrong.push(format!("{case}: sent {sent:?}, {answer}"));
        }
    };
    for status in [301, 302, 303, 307, 308] {
        for location in &locations {
            *redirect.lock().unwrap() = (status, location.clone());
            let case = format!("HTTP {status} to {location}");
            for side in ["buy", "sell"] {
                let order = client.place_order("near", "AAA/USDT", side, 5.0).await;
                let unclear = meaning(&order) == Meaning::Unclear;
                check(format!("{side}, {case}"), unclear, format!("{order:?}"));
                let limit = LimitOrderRequest {
                    exchange: "near".to_string(),
                    symbol: "AAA/USDT".to_string(),
                    side: side.to_string(),
                    quantity: 2.0,
                    price: 2.5,
                    post_only: true,
                };
                let order = client.place_limit_order(&limit).await;
                let unclear = matches!(order, Err(octobot::LimitOrderError::Uncertain(_)));
                check(
                    format!("limit {side}, {case}"),
                    unclear,
                    format!("{order:?}"),
                );
            }
            let answer = client.cancel_order("one").await;
            check(
                format!("cancel, {case}"),
                answer.is_err(),
                format!("{answer:?}"),
            );
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Requests that change no order follow a redirect as before.
#[tokio::test]
async fn other_requests_follow_a_redirect() {
    let (address, requests) = serve(vec![
        (ELSEWHERE, true),
        (ACCEPTED, true),
        (ELSEWHERE, true),
        (ACCEPTED, true),
    ])
    .await;
    let client = client(&address, 30.0);
    assert_eq!(client.refresh_portfolio().await, Ok(()));
    assert_eq!(requests.load(Ordering::SeqCst), 2);
    let _ = client.get_order_status("one").await;
    assert_eq!(requests.load(Ordering::SeqCst), 4);
}

#[tokio::test]
async fn an_order_that_never_left_is_a_refusal() {
    let order = client(&nobody().await, 30.0)
        .place_order("near", "AAA/USDT", "sell", 5.0)
        .await;
    assert_eq!(meaning(&order), Meaning::Refused, "{order:?}");
    let text = order.unwrap_err().to_string();
    assert!(text.contains("was not sent"), "{text}");

    // Nothing Gail itself refuses reaches OctoBot.
    let (address, requests) = serve(vec![(ACCEPTED, true)]).await;
    let client = client(&address, 30.0);
    for (side, amount_usd) in [
        ("hold", 5.0),
        ("sell", 0.0),
        ("sell", -1.0),
        ("buy", f64::NAN),
    ] {
        let order = client
            .place_order("near", "AAA/USDT", side, amount_usd)
            .await;
        assert_eq!(meaning(&order), Meaning::Refused, "{order:?}");
    }
    assert_eq!(requests.load(Ordering::SeqCst), 0);
}
