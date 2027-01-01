//! How much of a coin one sale is.
//!
//! The order names a quantity, so the price may move before it arrives. A sale
//! of a whole holding is the free holding itself, to the last digit: OctoBot
//! rounds it down to the venue's step, and nothing else stays behind.

use super::*;

/// The coins in which a venue takes its fees, if the account is set to that.
/// The fee of any other sale comes out of what the sale brings in, and so does
/// this one if the coin does not suffice (Binance, API documentation,
/// "Commission Rates"; Bitget, support, "BGB fee deduction").
const FEE_COINS: [(&str, &str); 2] = [("binance", "BNB"), ("bitget", "BGB")];

/// Two quantities are the same if they differ by less than this share. They
/// went through a multiplication and a division by a price, which keep about
/// 15 digits.
const ROUNDING: f64 = 1e-9;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct SaleSize {
    pub quantity: f64,
    /// Its value now, in whole cents.
    pub amount_usd: f64,
    /// More was wanted than there is.
    pub capped: bool,
}

/// The largest sale of a free holding: all of it, less the fee where the venue
/// may take the fee from the same coin.
pub(super) fn most(config: &TradingConfig, exchange: &str, symbol: &str, free: f64) -> f64 {
    let coin = symbol_base_asset(symbol).unwrap_or_default();
    let pays_fees = FEE_COINS.iter().any(|(venue, fee_coin)| {
        exchange.trim().eq_ignore_ascii_case(venue) && coin.eq_ignore_ascii_case(fee_coin)
    });
    if pays_fees {
        free * (1.0 - config.estimated_fee_bps / 10_000.0)
    } else {
        free
    }
}

/// A sale of `amount_usd`, worked out at the price `sized_at` if it was sized on
/// the holding, out of `most` at `price` now. `None` without a usable price.
pub(super) fn size(
    amount_usd: f64,
    sized_at: Option<f64>,
    most: f64,
    price: Option<f64>,
) -> Option<SaleSize> {
    let usable = |price: &f64| price.is_finite() && *price > 0.0;
    let price = price.filter(usable)?;
    let wanted = amount_usd / sized_at.filter(usable).unwrap_or(price);
    let quantity = if wanted < most * (1.0 - ROUNDING) {
        wanted
    } else {
        most
    };
    Some(SaleSize {
        quantity,
        amount_usd: (quantity * price * 100.0 * (1.0 + ROUNDING)).floor() / 100.0,
        capped: wanted > most * (1.0 + ROUNDING),
    })
}

/// The price at which the free part of a holding is valued: OctoBot's own
/// valuation, or the market's price if it has none.
pub(super) async fn price(
    octobot: &OctobotClient,
    exchange: &str,
    symbol: &str,
    free: f64,
    total: f64,
    value_usd: Option<f64>,
) -> Option<f64> {
    let mut value = sellable_value_usd(free, total, value_usd, None);
    if value.is_none()
        && let Ok(snapshot) = octobot.get_market_snapshot(exchange, symbol).await
    {
        value = sellable_value_usd(free, total, value_usd, Some(snapshot.price));
    }
    value
        .map(|value| value / free)
        .filter(|price| price.is_finite() && *price > 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As OctoBot rounds: the number as it is written in the order, cut off
    /// after the decimals of the venue's step.
    fn cut(quantity: f64, decimals: usize) -> String {
        let text = serde_json::to_value(quantity).unwrap().to_string();
        assert!(!text.contains('e'), "{text}");
        let (whole, rest) = text.split_once('.').unwrap_or((&text, ""));
        let rest = &rest[..rest.len().min(decimals)];
        format!("{whole}.{rest:0<decimals$}")
    }

    fn config() -> TradingConfig {
        TradingConfig {
            estimated_fee_bps: 20.0,
            ..TradingConfig::default()
        }
    }

    /// All of a holding that lies on a step of the venue, just below one and
    /// just above one: everything above the last full step is sold, and never
    /// more than there is.
    #[test]
    fn a_whole_holding_is_sold_to_the_last_full_step() {
        let near = [
            ("0.123", "0.123"),
            ("0.12299999", "0.122"),
            ("0.12300001", "0.123"),
        ];
        let far = [
            ("7.0415", "7.0415"),
            ("7.04149999", "7.0414"),
            ("7.04150001", "7.0415"),
        ];
        for (venue, decimals, cases) in [("binance", 3, near), ("bitget", 4, far)] {
            for (held, sold) in cases {
                let free: f64 = held.parse().unwrap();
                let most = most(&config(), venue, "AAA/USDT", free);
                assert_eq!(most, free);
                for planned_at in [0.371, 97.3, 845.0, 60_123.45] {
                    // The price moves between the plan and the order.
                    for change in [-0.3, -0.011, -0.001, 0.0, 0.001, 0.011, 0.3] {
                        let now = planned_at * (1.0 + change);
                        let amount_usd = free * planned_at;
                        let sale = size(amount_usd, Some(planned_at), most, Some(now)).unwrap();
                        let case = format!("{venue} {held} {planned_at} {change}: {sale:?}");
                        assert_eq!(cut(sale.quantity, decimals), sold, "{case}");
                        assert!(!sale.capped, "{case}");
                        assert!((sale.amount_usd - free * now).abs() <= 0.0101, "{case}");
                    }
                }
            }
        }
    }

    /// Where the venue may take the fee from the coin that is sold, room for the
    /// fee of our cost model stays.
    #[test]
    fn a_fee_coin_keeps_room_for_its_fee() {
        for (venue, symbol, pays_fees) in [
            ("binance", "BNB/USDT", true),
            ("Binance", "bnb/USDC", true),
            ("bitget", "BGB/USDT", true),
            ("bitget", "BNB/USDT", false),
            ("binance", "BGB/USDT", false),
            ("binance", "ETH/USDT", false),
        ] {
            let most = most(&config(), venue, symbol, 2.0);
            let expected = if pays_fees { 1.996 } else { 2.0 };
            assert!((most - expected).abs() < 1e-12, "{venue} {symbol}: {most}");
            // The fee fits into what is left.
            assert!(!pays_fees || most + most * 0.002 <= 2.0);
        }
    }

    #[test]
    fn a_part_is_sold_as_planned_and_more_than_all_is_capped() {
        let sale = |amount_usd, sized_at, price| {
            let sale = size(amount_usd, sized_at, 2.0, Some(price)).unwrap();
            (sale.quantity, sale.amount_usd, sale.capped)
        };
        // Sized in USD: the quantity follows the price of now.
        assert_eq!(sale(50.0, None, 100.0), (0.5, 50.0, false));
        // Sized on the holding: the quantity stays.
        assert_eq!(sale(50.0, Some(100.0), 80.0), (0.5, 40.0, false));
        // Less is there than was planned.
        for sized_at in [None, Some(100.0)] {
            assert_eq!(sale(300.0, sized_at, 100.0), (2.0, 200.0, true));
        }
        // Worth less than a cent: no sale, and not one of 10 USD.
        assert_eq!(size(10.0, None, 0.001, Some(5.0)).unwrap().amount_usd, 0.0);
        for price in [None, Some(0.0), Some(f64::NAN), Some(-1.0)] {
            assert_eq!(size(10.0, None, 2.0, price), None);
        }
    }
}
