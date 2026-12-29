#[cfg(feature = "dwg-acadrust")]
pub mod acadrust;
mod decoder;
pub mod pc3;
#[cfg(feature = "dwg-acadrust")]
pub mod plot_defaults;
pub mod plot_files;
mod primitive;
mod report;
pub mod support_files;
mod text;

pub use decoder::{
    CadDecoder, CadDrawing, CadSource, CadView, CollectSink, Extents, PrimitiveSink, ViewKind,
};
pub use primitive::{
    Arc, Circle, Ellipse, Fill, ItemHandle, Line, Origin, Point3, Polygon, Polyline, Primitive,
    PrimitiveKind, Spline, Text, TextAnchor, Vector3, undecoded_escape,
};
pub use report::{DecodeReport, Diagnostic, DiagnosticCode, PrimitiveCounts, Severity};
pub use text::{DisplayText, decode_escapes, display_text};
#[cfg(feature = "dwg-acadrust")]
pub(crate) use text::{gdt_text, height_factor};

use thiserror::Error;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CadError {
    #[error("{field} is {value}, and every number in the IR is finite")]
    NonFinite { field: &'static str, value: f64 },

    #[error("{field} is {value}, which is not above zero")]
    NonPositive { field: &'static str, value: f64 },

    #[error("{field} has zero length, so it names no direction")]
    ZeroLengthVector { field: &'static str },

    #[error("{field} starts and ends at {value}, so it sweeps nothing")]
    EmptySweep { field: &'static str, value: f64 },

    #[error("{field} has {got} vertices, and {need} is the minimum")]
    TooFewVertices {
        field: &'static str,
        got: usize,
        need: usize,
    },

    #[error("{field} has {got} entries against {expected} {against}")]
    CountMismatch {
        field: &'static str,
        got: usize,
        expected: usize,
        against: &'static str,
    },

    #[error("spline degree {degree} describes no curve")]
    SplineDegree { degree: u32 },

    #[error(
        "a degree {degree} spline needs {need} control points at the least, and this has {got}"
    )]
    SplineControlCount {
        degree: u32,
        need: usize,
        got: usize,
    },

    #[error(
        "{got} knots cannot parameterise {controls} control points, which need {need} at the least"
    )]
    SplineKnotCount {
        got: usize,
        controls: usize,
        need: usize,
    },

    #[error(
        "knot {index} is {found}, below the {previous} before it, and a knot vector never decreases"
    )]
    KnotsDecrease {
        index: usize,
        previous: f64,
        found: f64,
    },

    #[error(
        "text carries the undecoded transport escape {escape:?}, which is not what the drawing says"
    )]
    TextEscapeNotDecoded { escape: String },

    #[error(
        "a text primitive with no content is not drawable, and empty is not how a provider reports failure"
    )]
    TextEmpty,

    #[error("no view {index} in this drawing, which has {views}")]
    NoSuchView { index: u32, views: u32 },

    #[error("{decoder} does not recognise this source as a drawing it can read")]
    UnrecognisedSource { decoder: &'static str },

    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[error("the {provider} decoder failed")]
    Provider {
        provider: &'static str,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },

    #[error("the primitive sink refused a primitive")]
    Sink(#[source] Box<dyn std::error::Error + Send + Sync>),
}

impl CadError {
    #[must_use]
    pub fn provider(
        provider: &'static str,
        source: impl Into<Box<dyn std::error::Error + Send + Sync>>,
    ) -> Self {
        Self::Provider {
            provider,
            source: source.into(),
        }
    }

    #[must_use]
    pub fn sink(source: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> Self {
        Self::Sink(source.into())
    }

    #[must_use]
    pub fn to_diagnostic(&self) -> Diagnostic {
        Diagnostic::from_code(self.diagnostic_code(), self.to_string())
    }

    #[must_use]
    pub const fn diagnostic_code(&self) -> DiagnosticCode {
        match self {
            Self::TextEscapeNotDecoded { .. } => DiagnosticCode::TEXT_ESCAPE_NOT_DECODED,
            Self::TextEmpty => DiagnosticCode::TEXT_NOT_RECOVERED,
            Self::NonFinite { .. } => DiagnosticCode::NON_FINITE_GEOMETRY,
            Self::NonPositive { .. }
            | Self::ZeroLengthVector { .. }
            | Self::EmptySweep { .. }
            | Self::TooFewVertices { .. }
            | Self::CountMismatch { .. }
            | Self::SplineDegree { .. }
            | Self::SplineControlCount { .. }
            | Self::SplineKnotCount { .. }
            | Self::KnotsDecrease { .. } => DiagnosticCode::PRIMITIVE_REFUSED,
            Self::NoSuchView { .. }
            | Self::UnrecognisedSource { .. }
            | Self::Io(_)
            | Self::Provider { .. }
            | Self::Sink(_) => DiagnosticCode::DECODE_FAILED,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_provider_error_downcasts_back_to_its_own_type() {
        #[derive(Debug, thiserror::Error)]
        #[error("the handshake found version {found}")]
        struct Handshake {
            found: u32,
        }

        let err = CadError::provider("acadsharp", Handshake { found: 3 });
        let source = std::error::Error::source(&err).expect("the provider error is the source");
        let concrete = source
            .downcast_ref::<Handshake>()
            .expect("and it is still a Handshake");

        assert_eq!(
            concrete.found, 3,
            "the provider's own fields have to survive the wrap, or the variant \
             may as well have taken a String"
        );
    }

    #[test]
    fn a_sink_error_downcasts_back_to_its_own_type() {
        let err = CadError::sink(std::io::Error::other("disk went away"));
        let source = std::error::Error::source(&err).expect("the sink error is the source");

        assert!(
            source.downcast_ref::<std::io::Error>().is_some(),
            "a sink's io::Error has to come back as an io::Error"
        );
    }

    #[test]
    fn the_text_contracts_refusals_do_not_share_the_generic_code() {
        let codes = [
            CadError::TextEscapeNotDecoded {
                escape: r"\U+00B0".to_owned(),
            }
            .diagnostic_code(),
            CadError::TextEmpty.diagnostic_code(),
            CadError::NonFinite {
                field: "centre",
                value: f64::NAN,
            }
            .diagnostic_code(),
            CadError::NonPositive {
                field: "radius",
                value: 0.0,
            }
            .diagnostic_code(),
        ];

        assert_eq!(
            codes.len(),
            codes
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            "two of the four in {codes:?} answered the same code, so a report \
             cannot tell an undecoded escape from a non-finite coordinate or \
             a negative radius"
        );
    }

    #[test]
    fn a_non_finite_refusal_files_the_contract_code_the_provider_also_files() {
        let code = CadError::NonFinite {
            field: "centre",
            value: f64::INFINITY,
        }
        .diagnostic_code();

        assert_eq!(code, DiagnosticCode::NON_FINITE_GEOMETRY);
        assert_eq!(code.get(), 107, "the number is the specification's");
        assert!(code.is_contract_allocated());
        assert!(!code.is_core_allocated());
        assert!(!code.is_provider_allocated());
        assert_ne!(
            code,
            DiagnosticCode::PRIMITIVE_REFUSED,
            "the arm must not collapse onto the generic refusal"
        );
    }

    #[test]
    fn a_failure_that_is_not_a_refusal_does_not_file_as_a_refused_entity() {
        let failures = [
            CadError::NoSuchView { index: 4, views: 2 },
            CadError::UnrecognisedSource { decoder: "ladder" },
            CadError::Io(std::io::Error::other("disk went away")),
            CadError::provider("acadsharp", std::io::Error::other("handshake")),
            CadError::sink(std::io::Error::other("full")),
        ];

        for failure in &failures {
            let code = failure.diagnostic_code();
            assert_ne!(
                code,
                DiagnosticCode::PRIMITIVE_REFUSED,
                "{failure:?} is not a refused entity"
            );
            assert_eq!(code, DiagnosticCode::DECODE_FAILED, "{failure:?}");
            assert!(code.is_core_allocated());
        }
    }

    #[test]
    fn every_constructor_refusal_still_files_as_a_refused_entity() {
        let refusals = [
            CadError::NonPositive {
                field: "radius",
                value: 0.0,
            },
            CadError::ZeroLengthVector { field: "normal" },
            CadError::EmptySweep {
                field: "angle",
                value: 1.0,
            },
            CadError::TooFewVertices {
                field: "vertex",
                got: 1,
                need: 2,
            },
            CadError::CountMismatch {
                field: "bulge",
                got: 1,
                expected: 2,
                against: "vertices",
            },
            CadError::SplineDegree { degree: 0 },
            CadError::SplineControlCount {
                degree: 3,
                need: 4,
                got: 2,
            },
            CadError::SplineKnotCount {
                got: 1,
                controls: 4,
                need: 8,
            },
            CadError::KnotsDecrease {
                index: 1,
                previous: 2.0,
                found: 1.0,
            },
        ];
        for refusal in &refusals {
            assert_eq!(
                refusal.diagnostic_code(),
                DiagnosticCode::PRIMITIVE_REFUSED,
                "{refusal:?}"
            );
        }
    }

    #[test]
    fn an_error_becomes_a_diagnostic_under_its_own_code_and_severity() {
        let refusal = CadError::NonPositive {
            field: "radius",
            value: -4.5,
        };
        let diagnostic = refusal.to_diagnostic();
        assert_eq!(diagnostic.code(), refusal.diagnostic_code());
        assert_eq!(
            diagnostic.severity(),
            refusal.diagnostic_code().default_severity()
        );
        assert_eq!(diagnostic.message(), refusal.to_string());
    }

    #[test]
    fn a_refusal_names_the_field_and_the_value() {
        let err = CadError::NonPositive {
            field: "radius",
            value: -4.5,
        };
        let text = err.to_string();

        assert!(
            text.contains("radius") && text.contains("-4.5"),
            "{text:?} has to carry both the field and the value it refused"
        );
    }
}
