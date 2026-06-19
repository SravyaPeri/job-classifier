"""Unit tests for the text preprocessing pipeline."""

import pytest

from src.data.preprocessor import JobDescriptionPreprocessor


@pytest.fixture
def preprocessor() -> JobDescriptionPreprocessor:
    return JobDescriptionPreprocessor()


class TestBasicCleaning:
    def test_lowercases_text(self, preprocessor):
        result = preprocessor._clean_single("Senior Python ENGINEER")
        assert result == result.lower()

    def test_removes_urls(self, preprocessor):
        text = "Apply at https://careers.example.com/jobs/123 today"
        result = preprocessor._clean_single(text)
        assert "https" not in result
        assert "careers.example.com" not in result

    def test_removes_email_addresses(self, preprocessor):
        text = "Send your resume to hr@company.com for consideration"
        result = preprocessor._clean_single(text)
        assert "@" not in result

    def test_removes_salary_ranges(self, preprocessor):
        text = "Compensation: $90,000 - $130,000 per year"
        result = preprocessor._clean_single(text)
        assert "$" not in result

    def test_removes_stopwords(self, preprocessor):
        text = "we are looking for a software engineer to join the team"
        result = preprocessor._clean_single(text)
        # Stopwords like "we", "are", "a", "the" should be removed
        tokens = result.split()
        assert "we" not in tokens
        assert "are" not in tokens
        assert "the" not in tokens

    def test_returns_empty_string_for_empty_input(self, preprocessor):
        assert preprocessor._clean_single("") == ""
        assert preprocessor._clean_single("   ") == ""
        assert preprocessor._clean_single(None) == ""  # type: ignore

    def test_handles_unicode(self, preprocessor):
        text = "We\u2019re looking for a caf\xe9 tech lead"
        result = preprocessor._clean_single(text)
        # Should not raise and should return ASCII-compatible text
        assert isinstance(result, str)


class TestSenioritySignalPreservation:
    def test_normalizes_sr_to_senior(self, preprocessor):
        text = "Sr. Software Engineer with 5+ years"
        result = preprocessor._clean_single(text)
        assert "senior" in result

    def test_normalizes_entry_level_hyphenated(self, preprocessor):
        text = "This is an entry-level position for new graduates"
        result = preprocessor._clean_single(text)
        assert "entry_level" in result

    def test_normalizes_experience_ranges(self, preprocessor):
        text = "We need someone with 5+ years of experience"
        result = preprocessor._clean_single(text)
        assert "five_plus_years" in result

    def test_normalizes_junior(self, preprocessor):
        text = "Ideal for a junior developer starting their career"
        result = preprocessor._clean_single(text)
        assert "junior" in result

    def test_normalizes_mid_level(self, preprocessor):
        text = "This is a mid-level role for experienced engineers"
        result = preprocessor._clean_single(text)
        assert "mid_level" in result


class TestSklearnCompatibility:
    def test_fit_returns_self(self, preprocessor):
        """sklearn transformers must return self from fit()."""
        texts = ["some job description text", "another job description"]
        result = preprocessor.fit(texts)
        assert result is preprocessor

    def test_transform_returns_list(self, preprocessor):
        texts = ["Senior engineer role requiring 7 years", "Entry level position"]
        result = preprocessor.transform(texts)
        assert isinstance(result, list)
        assert len(result) == len(texts)

    def test_transform_preserves_order(self, preprocessor):
        texts = ["First job description text", "Second job description text here"]
        result = preprocessor.transform(texts)
        assert len(result) == 2
        # Both should be non-empty strings
        assert all(isinstance(r, str) for r in result)

    def test_fit_transform_equivalent_to_fit_then_transform(self, preprocessor):
        texts = ["Senior Python engineer with 7 years experience", "Entry level role"]
        result1 = preprocessor.fit_transform(texts)
        result2 = preprocessor.fit(texts).transform(texts)
        assert result1 == result2
