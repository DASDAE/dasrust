//! What planning warns.

/// A warning's category.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Category {
    User,
    Deprecation,
    DasCore,
}

/// A warning a plan gives, issued by the bindings when it is made.
#[derive(Clone, Debug, PartialEq)]
pub struct Warning {
    pub category: Category,
    pub message: String,
}
