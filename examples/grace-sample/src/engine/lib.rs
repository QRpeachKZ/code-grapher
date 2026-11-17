// MODULE_CONTRACT: Pure scoring engine. No allocations beyond Vec growth.

// START_BLOCK name=scoring_core
pub fn score(values: &[f32]) -> f32 {
    let mut sum = 0.0;
    for v in values {
        sum += v;
    }
    sum
}
// END_BLOCK
