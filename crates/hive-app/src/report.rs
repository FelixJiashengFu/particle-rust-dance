//! Shared helpers for rendering self-contained offline HTML reports.
//!
//! User-supplied data and translations are always serialized as inert JSON with
//! all five HTML/JS-breaking characters escaped (`<`, `>`, `&`, `\u{2028}`,
//! `\u{2029}`) and injected into a single `__HIVE_DATA__` placeholder.

use anyhow::{Context, Result};
use serde::Serialize;

include!(concat!(env!("OUT_DIR"), "/report_catalog_generated.rs"));

/// Shared WCAG 2.2 AA accessibility tokens and focus-outline rules injected into
/// standalone scientific HTML reports (`fluid`, `umbrella`, `landscape`).
pub const FREE_ENERGY_REPORT_A11Y_CSS: &str = include_str!("report_a11y.css");

/// Escapes serialized JSON for safe embedding inside an HTML `<script>` element.
pub fn escape_json_for_html(raw_json: &str) -> String {
    raw_json
        .replace('<', "\\u003c")
        .replace('>', "\\u003e")
        .replace('&', "\\u0026")
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029")
}

/// Serializes `value` to compact JSON and escapes it for HTML embedding.
pub fn serialize_json_for_html<T: Serialize>(value: &T) -> Result<String> {
    let raw = serde_json::to_string(value)?;
    Ok(escape_json_for_html(&raw))
}

fn replace_once(html: &str, placeholder: &str, replacement: &str) -> Result<String> {
    let (before, after) = html
        .split_once(placeholder)
        .with_context(|| format!("missing report template placeholder `{placeholder}`"))?;
    let mut out = String::with_capacity(before.len() + replacement.len() + after.len());
    out.push_str(before);
    out.push_str(replacement);
    out.push_str(after);
    Ok(out)
}

/// Injects shared accessibility CSS tokens and escaped JSON data into a standalone
/// offline HTML report template (`fluid`, `umbrella`, `landscape`).
///
/// The data payload is injected last so untrusted data can never expand earlier placeholders.
pub fn render_static_report(
    template: &str,
    data_placeholder: &str,
    escaped_json: &str,
) -> Result<String> {
    let with_a11y = replace_once(
        template,
        "__HIVE_REPORT_A11Y_CSS__",
        FREE_ENERGY_REPORT_A11Y_CSS.trim(),
    )?;
    replace_once(&with_a11y, data_placeholder, escaped_json)
}

/// Injects shared CSS tokens, build-validated translations, and escaped JSON data
/// into an offline HTML report template.
///
/// `__HIVE_DATA__` is injected last so untrusted user data can never interfere
/// with earlier template substitutions.
pub fn render_html<T: Serialize>(
    template: &str,
    data: &T,
    translations_json: &str,
) -> Result<String> {
    let with_tokens = replace_once(template, "__HIVE_CSS_TOKENS__", REPORT_TOKENS_CSS.trim())?;
    let with_tokens = with_tokens.replace(
        "__HIVE_REPORT_A11Y_CSS__",
        FREE_ENERGY_REPORT_A11Y_CSS.trim(),
    );
    let safe_translations = escape_json_for_html(translations_json);
    let with_translations =
        replace_once(&with_tokens, "__HIVE_TRANSLATIONS__", &safe_translations)?;
    let safe_data = serialize_json_for_html(data)?;
    replace_once(&with_translations, "__HIVE_DATA__", &safe_data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn escapes_all_five_html_and_js_line_separator_characters() {
        let payload = json!({
            "text": "</script><script>alert(1)</script> & a\u{2028}b\u{2029}c"
        });
        let escaped = serialize_json_for_html(&payload).unwrap();
        assert!(!escaped.contains('<'));
        assert!(!escaped.contains('>'));
        assert!(!escaped.contains('&'));
        assert!(!escaped.contains('\u{2028}'));
        assert!(!escaped.contains('\u{2029}'));
        assert!(escaped.contains("\\u003c/script\\u003e"));
        assert!(escaped.contains("\\u0026"));
        assert!(escaped.contains("\\u2028"));
        assert!(escaped.contains("\\u2029"));
    }

    #[test]
    fn render_html_injects_tokens_translations_and_data_without_reexpanding_user_data() {
        let template = "<style>__HIVE_CSS_TOKENS__</style>\
            <script id=\"translations\">__HIVE_TRANSLATIONS__</script>\
            <script id=\"data\">__HIVE_DATA__</script>";
        let data = json!({
            "name": "__HIVE_TRANSLATIONS__ </script> & \u{2028}\u{2029}"
        });
        let html = render_html(template, &data, r#"{"k":["en"]}"#).unwrap();
        assert!(html.contains("--hive-bg:"));
        assert!(html.contains(r#"{"k":["en"]}"#));
        assert!(html.contains("__HIVE_TRANSLATIONS__ \\u003c/script\\u003e \\u0026 \\u2028\\u2029"));
        assert!(!html.contains("</script> </script>"));
    }

    #[test]
    fn render_html_errors_when_data_placeholder_is_missing() {
        let err = render_html(
            "<style>__HIVE_CSS_TOKENS__</style>__HIVE_TRANSLATIONS__",
            &json!({}),
            "{}",
        )
        .unwrap_err();
        assert!(err.to_string().contains("__HIVE_DATA__"));
    }

    fn relative_luminance(hex: &str) -> f64 {
        let h = hex.strip_prefix('#').expect("hex color starts with #");
        let parse = |range: std::ops::Range<usize>| {
            let v = u8::from_str_radix(&h[range], 16).unwrap() as f64 / 255.0;
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * parse(0..2) + 0.7152 * parse(2..4) + 0.0722 * parse(4..6)
    }

    fn contrast_ratio(fg: &str, bg: &str) -> f64 {
        let (l1, l2) = (relative_luminance(fg), relative_luminance(bg));
        let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
        (hi + 0.05) / (lo + 0.05)
    }

    fn extract_css_var<'a>(css: &'a str, name: &str) -> &'a str {
        let needle = format!("{name}:");
        let rest = css
            .split_once(&needle)
            .unwrap_or_else(|| panic!("missing CSS variable {name}"))
            .1
            .trim_start();
        let end = rest.find([';', '}']).unwrap_or(rest.len());
        rest[..end].trim()
    }

    #[test]
    fn free_energy_html_reports_meet_landmark_table_scroll_meter_and_contrast_requirements() {
        let reports = [
            (
                "fluid",
                render_static_report(include_str!("fluid/report.html"), "__REPORT__", "{}")
                    .unwrap(),
            ),
            (
                "umbrella",
                render_html(
                    include_str!("umbrella/report.html"),
                    &json!({}),
                    UMBRELLA_TRANSLATIONS_JSON,
                )
                .unwrap(),
            ),
            (
                "landscape",
                render_html(
                    include_str!("landscape/report.html"),
                    &json!({}),
                    LANDSCAPE_TRANSLATIONS_JSON,
                )
                .unwrap(),
            ),
        ];

        for (name, rendered) in reports {
            assert!(!rendered.contains("__HIVE_DATA__"));
            assert!(!rendered.contains("__HIVE_TRANSLATIONS__"));
            assert!(
                !rendered.contains("__HIVE_REPORT_A11Y_CSS__"),
                "{name}: unexpanded a11y CSS placeholder"
            );
            assert!(rendered.contains("default-src 'none'"), "{name}: CSP");
            assert!(
                rendered.contains("script-src 'unsafe-inline'"),
                "{name}: CSP"
            );
            assert!(
                rendered.contains("style-src 'unsafe-inline'"),
                "{name}: CSP"
            );
            assert!(rendered.contains("base-uri 'none'"), "{name}: CSP");
            assert!(
                rendered.contains("--a11y-control-border:"),
                "{name}: missing shared CSS tokens"
            );
            assert!(
                rendered.contains("var(--a11y-control-border)"),
                "{name}: controls should use shared --a11y-control-border"
            );

            // Top-level landmarks: <header> before <main> and <footer> after </main>
            let header_pos = rendered.find("<header>").expect("missing <header>");
            let main_open = rendered.find("<main>").expect("missing <main>");
            let main_close = rendered.find("</main>").expect("missing </main>");
            let footer_pos = rendered.find("<footer>").expect("missing <footer>");
            assert!(
                header_pos < main_open,
                "{name}: <header> must be outside and before <main>"
            );
            assert!(
                footer_pos > main_close,
                "{name}: <footer> must be outside and after </main>"
            );

            // Every .scroll wrapper must be keyboard-focusable with role="region" and aria-label
            for chunk in rendered.split(r#"<div class="scroll""#).skip(1) {
                let tag = chunk.split_once('>').expect("closing >").0;
                assert!(
                    tag.contains(r#"tabindex="0""#),
                    "{name}: .scroll missing tabindex=\"0\": {tag}"
                );
                assert!(
                    tag.contains(r#"role="region""#),
                    "{name}: .scroll missing role=\"region\": {tag}"
                );
                assert!(
                    tag.contains("aria-label="),
                    "{name}: .scroll missing aria-label: {tag}"
                );
            }
        }

        // Table headers: scope="col" on static <th> in umbrella and dynamic <th> in fluid
        let fluid = include_str!("fluid/report.html");
        assert!(fluid.contains("c.scope='col'"));
        assert!(!fluid.contains("#afbfbd"));
        assert!(!fluid.contains("#9db4b5"));
        assert!(!fluid.contains("#c36a24"));

        let umbrella = include_str!("umbrella/report.html");
        for chunk in umbrella.split("<th").skip(1) {
            let tag = chunk.split_once('>').expect("closing >").0;
            if !tag.is_empty() && !tag.starts_with(' ') {
                continue;
            }
            assert!(
                tag.contains(r#"scope="col""#),
                "umbrella <th> missing scope=\"col\": <th{tag}>"
            );
        }
        assert!(umbrella.contains("m.setAttribute('aria-label'"));
        assert!(umbrella.contains("t('overlapBetween'"));
        assert!(UMBRELLA_TRANSLATIONS_JSON.contains("Overlap between "));
        assert!(UMBRELLA_TRANSLATIONS_JSON.contains("重叠度："));
        assert!(!umbrella.contains("#afbfbd"));
        assert!(!umbrella.contains("#a4ddd2"));

        // WCAG 2.2 AA contrast thresholds on shared CSS tokens
        let css = FREE_ENERGY_REPORT_A11Y_CSS;
        let border = extract_css_var(css, "--a11y-control-border");
        for bg in ["#ffffff", "#f4f5ef", "#f0f6f5"] {
            assert!(
                contrast_ratio(border, bg) >= 3.0,
                "control border {border} on {bg} must be >= 3.0:1"
            );
        }
        let focus = extract_css_var(css, "--a11y-focus-ring");
        for bg in ["#ffffff", "#f4f5ef", "#f0f6f5"] {
            assert!(
                contrast_ratio(focus, bg) >= 3.0,
                "focus ring {focus} on {bg} must be >= 3.0:1"
            );
        }
        assert!(contrast_ratio("#f2a23a", "#123242") >= 3.0);

        for token in [
            "--a11y-series-teal",
            "--a11y-series-purple",
            "--a11y-series-amber",
            "--a11y-series-blue",
        ] {
            let color = extract_css_var(css, token);
            assert!(
                contrast_ratio(color, "#ffffff") >= 4.5,
                "legend/text series {token} ({color}) on #ffffff must be >= 4.5:1"
            );
        }
        for token in ["--a11y-series-replicate", "--a11y-series-ci"] {
            let color = extract_css_var(css, token);
            assert!(
                contrast_ratio(color, "#ffffff") >= 3.0,
                "non-text series {token} ({color}) on #ffffff must be >= 3.0:1"
            );
        }
    }
}
