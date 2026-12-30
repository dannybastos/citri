require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/rx7900xtx/sampling'

class Inkling2SamplingTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  def test_effort_levels_map_like_the_template
    expected = {'none' => 0.0, 'minimal' => 0.1, 'low' => 0.2, 'medium' => 0.7, 'high' => 0.9, 'xhigh' => 0.99, 'max' => 0.99}
    expected.each do |name, number|
      assert_equal number, Q::Sampling.effort_number(name)
      assert_in_delta number, Q::Sampling.effort_number(" #{name} "), 1e-12
    end
    assert_equal 0.9, Q::Sampling.effort_number(nil)
    assert_equal 0.5, Q::Sampling.effort_number(0.5)
    assert_equal 0.0, Q::Sampling.effort_number(0)
  end

  def test_effort_formatting_matches_the_template
    assert_equal '0', Q::Sampling.format_effort_number(0.0)
    assert_equal '0.1', Q::Sampling.format_effort_number(0.1)
    assert_equal '0.9', Q::Sampling.format_effort_number(0.9)
    assert_equal '0.99', Q::Sampling.format_effort_number(0.99)
    assert_equal '1e-05', Q::Sampling.format_effort_number(1e-5)
    assert_equal '1e+16', Q::Sampling.format_effort_number(1e16)
  end

  def test_rejects_unknown_and_out_of_range_effort
    error = assert_raises(ArgumentError) { Q::Sampling.effort_number('bogus') }
    assert_equal 'Unknown reasoning_effort: bogus', error.message
    error = assert_raises(ArgumentError) { Q::Sampling.new(reasoning: 1.0) }
    assert_equal 'reasoning_effort must be in [0.0, 0.99]', error.message
    assert_raises(ArgumentError) { Q::Sampling.new(reasoning: -0.1) }
    assert_raises(ArgumentError) { Q::Sampling.new(reasoning: 'none', top_p: 0) }
    assert_raises(ArgumentError) { Q::Sampling.new(reasoning: 'none', top_k: 0) }
    assert_raises(ArgumentError) { Q::Sampling.new(reasoning: 'none', temperature: -1) }
    assert_raises(ArgumentError) { Q::Sampling.new(reasoning: 'none', min_p: 2) }
  end

  def test_defaults_come_from_model_metadata_and_flags_override
    defaults = {temperature: 1.0, top_p: 1.0, top_k: 50, min_p: 0.0}
    sampling = Q::Sampling.new(reasoning: 'high', defaults: defaults)
    assert_equal [1.0, 1.0, 50, 0.0, 0.0, 1.0], [sampling.temperature, sampling.top_p, sampling.top_k, sampling.min_p,
                                                   sampling.presence_penalty, sampling.repetition_penalty]
    assert_equal 'high', sampling.reasoning
    assert_equal '0.9', sampling.effort_text

    custom = Q::Sampling.new(reasoning: 0.5, defaults: defaults, temperature: 0.7, top_p: 0.9, top_k: 20, min_p: 0.05,
                             presence_penalty: 0.2, repetition_penalty: 1.1)
    assert_equal [0.7, 0.9, 20, 0.05, 0.2, 1.1], [custom.temperature, custom.top_p, custom.top_k, custom.min_p,
                                                   custom.presence_penalty, custom.repetition_penalty]
    assert_equal '0.5', custom.effort_text
    assert_equal 0.5, custom.effort_number
    assert_predicate custom, :penalties?
    refute_predicate Q::Sampling.new(reasoning: 'none'), :penalties?
    assert_predicate Q::Sampling.new(reasoning: 'none', temperature: 0), :greedy?
  end

  def test_reasoning_temperature_follows_the_output_state
    sampling = Q::Sampling.new(reasoning: 'high', temperature: 0.2, reasoning_temperature: 1.5)
    assert_nil sampling.stream_temperature
    sampling.thinking = true
    assert_equal 1.5, sampling.stream_temperature
    sampling.thinking = false
    assert_nil sampling.stream_temperature
    assert_nil Q::Sampling.new(reasoning: 'high', temperature: 0.2).tap { |s| s.thinking = true }.stream_temperature
  end
end
