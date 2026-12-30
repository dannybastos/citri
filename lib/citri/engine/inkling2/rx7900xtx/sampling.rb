require_relative 'base'
require_relative 'template_json'

class Citri::Engine::Inkling2::RX7900XTX
  # Inkling-2-Mini sampling settings. Reasoning effort accepts the template's
  # level names or a number in [0.0, 0.99]; defaults come from the GGUF
  # general.sampling.* metadata (temperature 1.0, top_p 1.0, top_k 50).
  class Sampling
    EFFORTS = %w[none minimal low medium high xhigh max].freeze
    DEFAULT_EFFORT = 'high'.freeze
    EFFORT_LEVELS = {
      'none' => 0.0, 'minimal' => 0.1, 'low' => 0.2, 'medium' => 0.7,
      'high' => 0.9, 'xhigh' => 0.99, 'max' => 0.99
    }.freeze
    DEFAULT_DEFAULTS = {temperature: 1.0, top_p: 1.0, top_k: 50, min_p: 0.0}.freeze
    attr_reader :reasoning, :temperature, :reasoning_temperature, :top_k, :top_p, :min_p, :presence_penalty, :repetition_penalty

    # Same rules as the embedded chat template: names must be known (trimmed),
    # numbers must be within [0.0, 0.99] and an absent effort defaults to high.
    def self.effort_number(value)
      return EFFORT_LEVELS.fetch(DEFAULT_EFFORT) if value.nil?
      if value.is_a?(String)
        key = value.strip
        raise ArgumentError, "Unknown reasoning_effort: #{value}" unless EFFORT_LEVELS.key?(key)
        EFFORT_LEVELS.fetch(key)
      elsif value.is_a?(Numeric)
        num = Float(value)
        raise ArgumentError, 'reasoning_effort must be in [0.0, 0.99]' if num.nan? || num < 0.0 || num > 0.99
        num
      else
        raise ArgumentError, "Unknown reasoning_effort: #{value}"
      end
    end

    def self.format_effort_number(num)
      num == 0.0 ? '0' : TemplateJson.python_float(num)
    end

    def initialize(reasoning: DEFAULT_EFFORT, draft: nil, temperature: nil, reasoning_temperature: nil, top_p: nil, top_k: nil,
                   min_p: nil, presence_penalty: nil, repetition_penalty: nil, defaults: DEFAULT_DEFAULTS)
      @reasoning = reasoning.nil? ? DEFAULT_EFFORT : reasoning
      effort_number
      base = DEFAULT_DEFAULTS.merge(defaults)
      @draft = draft
      @temperature = Float(temperature.nil? ? base.fetch(:temperature) : temperature)
      @reasoning_temperature = reasoning_temperature.nil? ? nil : Float(reasoning_temperature)
      @top_k = Integer(top_k.nil? ? base.fetch(:top_k) : top_k)
      @top_p = Float(top_p.nil? ? base.fetch(:top_p) : top_p)
      @min_p = Float(min_p.nil? ? base.fetch(:min_p) : min_p)
      @presence_penalty = Float(presence_penalty.nil? ? 0.0 : presence_penalty)
      @repetition_penalty = Float(repetition_penalty.nil? ? 1.0 : repetition_penalty)
      raise ArgumentError, 'temperature must be finite and nonnegative' unless @temperature.finite? && @temperature >= 0
      if @reasoning_temperature && !(@reasoning_temperature.finite? && @reasoning_temperature >= 0)
        raise ArgumentError, 'reasoning_temperature must be finite and nonnegative'
      end
      raise ArgumentError, 'top-k must be positive' unless @top_k.positive?
      raise ArgumentError, 'top-p must be greater than 0 and at most 1' unless @top_p.positive? && @top_p <= 1
      raise ArgumentError, 'min-p must be between 0 and 1' unless @min_p.between?(0, 1)
      raise ArgumentError, 'presence penalty must be finite' unless @presence_penalty.finite?
      raise ArgumentError, 'repetition penalty must be finite and positive' unless @repetition_penalty.finite? && @repetition_penalty.positive?
    end

    def effort_number = self.class.effort_number(@reasoning)
    def effort_text = self.class.format_effort_number(effort_number)
    def greedy? = @temperature.zero?
    def penalties? = !@presence_penalty.zero? || @repetition_penalty != 1.0
  end
end
