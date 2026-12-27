import math

import pytest

import sanity_check
from uncertainty import SampledAnswer, score_answers
from uncertainty.nli import NliModel


def entails_from(*pairs):
    return lambda a, b: (a, b) in pairs


def answers(**probabilities):
    return [SampledAnswer(text, p) for text, p in probabilities.items()]


def test_sanity_check_of_the_brief():
    assert sanity_check.main() == 0


def test_pignistic_values_of_table_2():
    sampled = [SampledAnswer(t, p) for t, p in zip(sanity_check.ANSWERS, [0.4, 0.1, 0.1, 0.1, 0.1])]
    result = score_answers(sampled, lambda a, b: (a, b) in sanity_check.ENTAILMENTS)
    assert sorted(p for _, p in result.pignistic) == pytest.approx([0.04, 0.09, 0.14, 0.19, 0.54])
    assert result.unobserved_mass == pytest.approx(0.2)


def test_repeated_answer_is_counted_once():
    once = score_answers([SampledAnswer("paris", 0.6)], entails_from())
    five_times = score_answers([SampledAnswer("paris", 0.6)] * 5, entails_from())
    assert five_times == once
    assert once.se == 0  # SE sees no uncertainty...
    assert once.evse == pytest.approx(0.7219, abs=1e-4)  # ...EVSE sees the missing 0.4


def test_certain_answer_has_zero_uncertainty():
    result = score_answers([SampledAnswer("paris", 1.0)], entails_from())
    assert result.evse == 0 and result.se == 0


def test_vague_answer_with_two_precise_ones_adds_no_extra_element():
    result = score_answers(
        answers(qe=0.2, qe1=0.2, qe2=0.2), entails_from(("qe1", "qe"), ("qe2", "qe"))
    )
    assert {label for label, _ in result.pignistic} == {"qe1", "qe2", "any other answer"}


def test_chain_of_vaguer_answers():
    result = score_answers(
        answers(a=0.1, b=0.1, c=0.1), entails_from(("a", "b"), ("b", "c"), ("a", "c"))
    )
    assert {label for label, _ in result.pignistic} == {"a", "b but not a", "c but not b", "any other answer"}
    assert sum(p for _, p in result.pignistic) == pytest.approx(1)


def test_works_for_any_number_of_samples():
    sampled = [SampledAnswer(f"answer {i}", 0.05) for i in range(10)]
    unobserved = [score_answers(sampled[:m], entails_from()).unobserved_mass for m in (3, 5, 10)]
    assert unobserved == pytest.approx([0.85, 0.75, 0.5])


def test_probability_from_token_logprobs():
    answer = SampledAnswer.from_token_logprobs("paris", [math.log(0.5), math.log(0.8)])
    assert answer.probability == pytest.approx(0.4)


def test_probabilities_above_one_are_normalised():
    result = score_answers(answers(a=0.8, b=0.8), entails_from())
    assert result.unobserved_mass == 0
    assert result.cluster_probabilities == pytest.approx([0.5, 0.5])
    assert result.evse == pytest.approx(1)


@pytest.mark.parametrize("bad", [[], [SampledAnswer("a", 1.5)], [SampledAnswer("a", math.nan)]])
def test_bad_input_is_refused(bad):
    with pytest.raises(ValueError):
        score_answers(bad, entails_from())


def test_nli_cache_is_reused_without_the_model(tmp_path):
    path = tmp_path / "nli.json"
    first = NliModel("some-model", path)
    first._predict = lambda premise, hypothesis: "entailment"
    assert first.for_question("Who?")("a", "b")
    first.save_cache()
    second = NliModel("some-model", path)
    second._predict = None  # would fail if called
    assert second.for_question("Who?")("a", "b")


def test_answer_with_the_same_text_as_a_label_is_kept_apart():
    result = score_answers([SampledAnswer("any other answer", 0.4)], entails_from())
    assert len(result.pignistic) == 2
    assert result.evse > 0
