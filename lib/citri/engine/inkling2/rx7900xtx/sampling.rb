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
    HISTORY = 64
    attr_reader :reasoning, :temperature, :reasoning_temperature, :top_k, :top_p, :min_p, :presence_penalty, :repetition_penalty
    # Whether the generated stream is inside a thinking block, which the
    # reasoning temperature applies to.
    attr_accessor :thinking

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
      @thinking = false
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

    # The temperature override of the current output state: the reasoning
    # temperature inside a thinking block, nil (the request's) otherwise.
    def stream_temperature = @thinking ? @reasoning_temperature : nil

    # Samples one token from a float32 logits buffer (one word per vocabulary
    # entry). The caller may override the temperature for a thinking block.
    def sample_logits(logits_bytes, vocab:, rng:, history: nil, temperature: nil)
      logits = logits_bytes.unpack('e*')
      logits = logits[0, vocab] if logits.size > vocab
      apply_penalties(logits, history) if history && penalties?
      temp = temperature.nil? ? @temperature : Float(temperature)
      return argmax(logits) if temp.zero?
      k = [@top_k, vocab].min
      candidates = top_candidates(logits, k)
      peak = candidates.first[0]
      values = candidates.map { |value, _| Math.exp((value - peak) / temp) }
      limit = @top_p * values.sum
      kept = []
      total = 0.0
      candidates.each_with_index do |(_, id), i|
        value = values[i]
        break if value < @min_p
        kept << [id, value]
        total += value
        break if total >= limit
      end
      draw = rng.rand * total
      kept.each do |id, value|
        draw -= value
        return id if draw.negative?
      end
      kept.last[0]
    end

    private

    def apply_penalties(logits, history)
      history.uniq.each do |id|
        next unless id >= 0 && id < logits.size
        logits[id] -= @presence_penalty unless @presence_penalty.zero?
        next if @repetition_penalty == 1.0
        logits[id] = logits[id].positive? ? logits[id] / @repetition_penalty : logits[id] * @repetition_penalty
      end
    end

    # The k largest (value, index) pairs in descending value order (lower
    # index first on ties). Array#max(n) plus one scan over the buffer is C
    # code except for the scan: 7 ms per 200k-entry token against 20 ms for
    # each_with_index.max_by(k), whose block runs once per vocabulary entry.
    def top_candidates(logits, k)
      threshold = logits.max(k).last
      hits = []
      i = 0
      n = logits.size
      while i < n
        value = logits[i]
        hits << [value, i] if value >= threshold
        i += 1
      end
      hits.sort_by! { |value, i| [-value, i] }
      hits.first(k)
    rescue ArgumentError
      # NaN in the buffer: the C comparison fails, fall back to the block scan.
      logits.each_with_index.max_by(k) { |value, _| value }
    end

    def argmax(logits)
      peak = logits.max
      logits.index(peak)
    rescue ArgumentError
      # NaN in the buffer (see top_candidates): the sequential comparison keeps the
      # first entry when nothing compares greater than it.
      best_id = 0
      best = logits[0]
      logits.each_with_index do |value, i|
        next unless value > best
        best = value
        best_id = i
      end
      best_id
    end
  end
end
