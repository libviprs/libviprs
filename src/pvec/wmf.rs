//! A bounded player for the Windows metafile (WMF) preview of an embedded OLE object (issue #1748).
//!
//! The player arrives with the fix; until then every input is refused, so the tests that describe
//! it are red for their own reason and not for a missing module.

use super::emf::{EmfDrawing, EmfRefusal};

/// Plays `bytes` and maps the picture onto the rectangle whose upper-left and lower-right corners
/// are `upper_left` and `lower_right`.
///
/// # Errors
///
/// An [`EmfRefusal`] for a preview that is not a WMF, is malformed, or is over a limit.
pub fn play(
    _bytes: &[u8],
    _upper_left: [f64; 2],
    _lower_right: [f64; 2],
) -> Result<EmfDrawing, EmfRefusal> {
    Err(EmfRefusal::NotAMetafile)
}
