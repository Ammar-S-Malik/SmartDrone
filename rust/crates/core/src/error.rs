//! Everything this crate can refuse to do. Where Python raises ValueError, a function here
//! returns one of these, and the caller has to decide what happens next.

use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum Error {
    #[error("height, pixel pitch and focal length must all be positive")]
    CameraNotPositive,
    #[error("not a place on Earth, or too far from the origin")]
    OffTheMap,

    #[error("the searched area must be a positive number of square metres")]
    NoArea,
    #[error("the filter needs at least one particle")]
    NoParticles,

    #[error("at least one positive window is needed")]
    NoWindow,
    #[error("a leg can remember between 1 and {0} fixes")]
    LegMemory(usize),
    #[error("the usual change of scale can be learned from 1 to {0} steps")]
    ZoomMemory(usize),
    #[error("the scale can be carried on from 1 to {0} matches")]
    ZoomFixes(usize),
    #[error("growth by terms needs the recorded heading at every step")]
    NoHeading,

    #[error("a run needs at least one frame")]
    NoFrames,
    #[error("all four arrays of a run must be equally long")]
    UnequalLengths,
    #[error("protection level is nan; use infinity where nothing is promised")]
    LevelIsNan,
    #[error("a frame promises a protection level but has no position error")]
    PromiseWithoutError,
    #[error("time and distance flown must never decrease")]
    GoesBackwards,
}
