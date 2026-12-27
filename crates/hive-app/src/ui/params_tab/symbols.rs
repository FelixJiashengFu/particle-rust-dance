//! Printed symbols and spoken names of force coefficients.

use crate::ui::i18n::{Msg, UiLang};

/// Canonical force coefficients get their conventional printed symbols. The YAML key
/// remains in the tooltip. Unknown coefficients and user-defined labels stay literal.
pub(super) fn force_symbol(key: &str) -> Option<&str> {
    Some(match key {
        "De" | "de" => "D_e",
        "r0" => "r_0",
        "re" => "r_e",
        "epsilon" => "ε",
        "sigma" => "σ",
        "alpha" => "α",
        "beta" => "β",
        "gamma" => "γ",
        "kappa" => "κ",
        "lambda" => "λ",
        "lambda1" => "λ_1",
        "lambda2" => "λ_2",
        "lambda3" => "λ_3",
        "cosTheta0" => r"\mathrm{cos}(θ_0)",
        "fx" => "F_x",
        "fy" => "F_y",
        "fz" => "F_z",
        "ex" => "E_x",
        "ey" => "E_y",
        "ez" => "E_z",
        "bx" => "B_x",
        "by" => "B_y",
        "bz" => "B_z",
        "cutoff" => "r_c",
        "switchOn" => r"r_{\mathrm{on}}",
        "switchOff" => r"r_{\mathrm{off}}",
        key if key.len() == 1 && key.as_bytes()[0].is_ascii_alphabetic() => key,
        _ => return None,
    })
}

pub(super) fn force_param_spoken_name(lang: UiLang, key: &str) -> Option<&'static str> {
    let msg = match key {
        "De" | "de" => Msg::SpokenDe,
        "r0" => Msg::SpokenR0,
        "re" => Msg::SpokenRe,
        "epsilon" => Msg::SpokenEpsilon,
        "sigma" => Msg::SpokenSigma,
        "alpha" => Msg::SpokenAlpha,
        "beta" => Msg::SpokenBeta,
        "gamma" => Msg::SpokenGamma,
        "kappa" => Msg::SpokenKappa,
        "lambda" => Msg::SpokenLambda,
        "lambda1" => Msg::SpokenLambda1,
        "lambda2" => Msg::SpokenLambda2,
        "lambda3" => Msg::SpokenLambda3,
        "cosTheta0" => Msg::SpokenCostheta0,
        "fx" => Msg::SpokenFx,
        "fy" => Msg::SpokenFy,
        "fz" => Msg::SpokenFz,
        "ex" => Msg::SpokenEx,
        "ey" => Msg::SpokenEy,
        "ez" => Msg::SpokenEz,
        "bx" => Msg::SpokenBx,
        "by" => Msg::SpokenBy,
        "bz" => Msg::SpokenBz,
        "cutoff" => Msg::SpokenCutoff,
        "switchOn" => Msg::SpokenSwitchOn,
        "switchOff" => Msg::SpokenSwitchOff,
        _ => return None,
    };
    Some(lang.tr(msg))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_of_a_smooth_cutoff_has_a_symbol_and_a_name_in_every_language() {
        assert_eq!(force_symbol("switchOn"), Some(r"r_{\mathrm{on}}"));
        for lang in UiLang::ALL {
            let names = ["switchOn", "switchOff"].map(|key| force_param_spoken_name(lang, key));
            assert!(names.iter().all(Option::is_some) && names[0] != names[1]);
        }
    }
}
