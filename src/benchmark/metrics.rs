use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextMetrics {
    pub normalized_similarity: f64,
    pub character_error_rate: f64,
    pub exact_match: bool,
    pub reference_chars: usize,
    pub prediction_chars: usize,
    pub edit_distance: usize,
}

pub fn evaluate_text(reference: &str, prediction: &str) -> TextMetrics {
    let normalized_reference = normalize_text(reference);
    let normalized_prediction = normalize_text(prediction);
    let edit_distance = levenshtein(&normalized_reference, &normalized_prediction);

    let reference_chars = normalized_reference.chars().count();
    let prediction_chars = normalized_prediction.chars().count();
    let max_chars = reference_chars.max(prediction_chars);

    let normalized_similarity = if max_chars == 0 {
        1.0
    } else {
        1.0 - (edit_distance as f64 / max_chars as f64)
    };

    let character_error_rate = if reference_chars == 0 {
        if prediction_chars == 0 { 0.0 } else { 1.0 }
    } else {
        edit_distance as f64 / reference_chars as f64
    };

    TextMetrics {
        normalized_similarity,
        character_error_rate,
        exact_match: normalized_reference == normalized_prediction,
        reference_chars,
        prediction_chars,
        edit_distance,
    }
}

fn normalize_text(input: &str) -> String {
    input
        .replace("\r\n", "\n")
        .lines()
        .map(str::trim_end)
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_owned()
}

fn levenshtein(left: &str, right: &str) -> usize {
    if left == right {
        return 0;
    }

    let left_chars: Vec<char> = left.chars().collect();
    let right_chars: Vec<char> = right.chars().collect();

    if left_chars.is_empty() {
        return right_chars.len();
    }

    if right_chars.is_empty() {
        return left_chars.len();
    }

    let mut previous: Vec<usize> = (0..=right_chars.len()).collect();
    let mut current = vec![0usize; right_chars.len() + 1];

    for (row, left_char) in left_chars.iter().enumerate() {
        current[0] = row + 1;

        for (column, right_char) in right_chars.iter().enumerate() {
            let substitution_cost = usize::from(left_char != right_char);
            current[column + 1] = (current[column] + 1)
                .min(previous[column + 1] + 1)
                .min(previous[column] + substitution_cost);
        }

        previous.clone_from(&current);
    }

    previous[right_chars.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_expected_text_metrics() {
        let metrics = evaluate_text("hello world", "hello rust");

        assert!(metrics.normalized_similarity < 1.0);
        assert!(metrics.character_error_rate > 0.0);
        assert!(!metrics.exact_match);
    }

    #[test]
    fn treats_trailing_spaces_and_crlf_as_equal() {
        let metrics = evaluate_text("hello  \r\nworld\n", "hello\nworld");

        assert!(metrics.exact_match);
        assert_eq!(metrics.edit_distance, 0);
    }
}
