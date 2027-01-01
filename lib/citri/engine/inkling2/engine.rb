require_relative 'rx7900xtx/base'
require_relative 'rx7900xtx/gguf'
require_relative 'rx7900xtx/model'
require_relative 'rx7900xtx/template_json'
require_relative 'rx7900xtx/sampling'
require_relative 'rx7900xtx/chat'
require_relative 'rx7900xtx/models'
require_relative 'rx7900xtx/images'
require_relative 'rx7900xtx/dspark_model'
require_relative 'rx7900xtx/dspark_layout'
require_relative 'rx7900xtx/memory_budget'
require_relative 'rx7900xtx/graph'
require_relative 'rx7900xtx/dspark_graph'
require_relative 'rx7900xtx/dspark'
require_relative 'rx7900xtx/prompt_cache'
require_relative 'rx7900xtx/native'
require 'citri/open_ai'
require 'citri/hf_cache'

class Citri::Engine::Inkling2::RX7900XTX
  include Citri::OpenAI

  def self.valid_options
    {
      '-m, --model SPEC' => "#{Models::PRESETS.keys.join(' or ')}, downloaded from the Hugging Face Hub, or a local GGUF (default #{Models::DEFAULT})",
      '--context-size N' => 'Context capacity in tokens (default: 262144 for f16 or up to 1048576 for q8_0, capped by the model/VRAM/arena)',
      '--kv-type TYPE' => 'KV cache type: f16 or q8_0 (default f16; q8_0 enables Hadamard on global layers unless CITRI_NO_HADAMARD=1)',
      '--mmproj FILE' => 'Accept images, encoded with this vision projector GGUF (or ista:mmproj; default: off)',
      '--draft FILE' => 'Use this DSpark draft GGUF (or ista:dspark for the preset; default: no draft)',
      '--disable-draft' => 'Decode without a DSpark drafter (default)',
      '--draft-width N' => 'Speculative verification width: 2, 4 or 8 (default 4)',
      '--draft-p-min P' => 'Minimum DSpark confidence to keep a proposal (0 disables; requires a confidence head; default 0)',
      '--gpu INDEX' => 'Vulkan GPU index (default: an RX 7900 XTX, else another RDNA3 or RDNA4 Radeon)',
      '--model-id NAME' => 'Model ID reported by the API (default: the GGUF general.name)',
      '--max-output-tokens N' => 'Output token cap (default remaining context)',
      '--seed N' => 'Sampling seed (default random per request)',
      '--reasoning LEVEL' => "Inkling-2 effort: #{Sampling::EFFORTS.join(', ')}, or a number from 0.0 to 0.99 (default #{Sampling::DEFAULT_EFFORT})",
      '--temperature N' => 'Sampling temperature (default 1.0; 0 for greedy)',
      '--reasoning-temperature N' => 'Temperature during reasoning (defaults to --temperature)',
      '--top-p P' => 'Nucleus probability (default 1.0)',
      '--top-k K' => 'Candidate count (default 50)',
      '--min-p P' => 'Minimum probability relative to the most likely token (default 0)',
      '--presence-penalty N' => 'Presence penalty for recent tokens (default 0)',
      '--repetition-penalty N' => 'Repetition penalty for recent tokens (default 1)',
      '--parallel N' => 'Resident conversation slots, 1 to 4 (default 1; also the OpenAI parallel limit; not supported with --draft yet)',
      '--cache-sessions N' => 'Cached sessions including the active one (default 4)',
      '--cache-storage MODE' => 'Prompt cache storage: file or ram (default ram)',
      '--cache-size MIB' => 'Prompt cache budget in MiB (default 4096)'
    }
  end

  attr_reader :model_id, :context_size, :default_seed, :max_output_tokens, :kv_type, :draft_width, :draft_p_min

  def initialize(model: Models::DEFAULT, context_size: nil, gpu: nil, model_id: nil, max_output_tokens: nil, seed: nil,
                 reasoning: Sampling::DEFAULT_EFFORT, temperature: nil, reasoning_temperature: nil,
                 top_p: nil, top_k: nil, min_p: nil, presence_penalty: nil, repetition_penalty: nil,
                 cache_sessions: 4, cache_storage: :ram, cache_size: 4096, kv_type: 'f16',
                 draft: nil, draft_width: 4, draft_p_min: 0.0, mmproj: nil, parallel: 1)
    @kv_type = KVLayout.normalize(kv_type)
    slots = integer('parallel', parallel)
    @parallel = MemoryBudget.resident_slots(slots)
    raise ArgumentError, '--parallel must be an integer between 1 and 4' unless @parallel.between?(1, MemoryBudget::MAX_SLOTS)
    unless [nil, true, false].include?(draft) || draft.is_a?(String)
      raise ArgumentError, 'draft must be a file, true (preset) or false'
    end
    @draft_width = integer('draft-width', draft_width)
    unless [2, 4, 8].include?(@draft_width)
      raise ArgumentError, "draft-width must be 2, 4 or 8, not #{@draft_width}"
    end
    @draft_p_min = begin
      Float(draft_p_min)
    rescue ArgumentError, TypeError
      raise ArgumentError, 'draft-p-min must be a number'
    end
    unless @draft_p_min.finite? && @draft_p_min.between?(0.0, 1.0)
      raise ArgumentError, 'draft-p-min must be between 0 and 1'
    end
    raise ArgumentError, "draft file not found: #{draft}" if draft.is_a?(String) && draft != Models::DRAFT_PRESET && !File.file?(draft)
    mmproj_path = Models.resolve_mmproj(mmproj)
    Images.check(mmproj_path) if mmproj_path

    requested_context = context_size.nil? ? nil : integer('context-size', context_size)
    raise ArgumentError, 'context-size must be positive' if requested_context && !requested_context.positive?
    gpu_index = gpu.nil? ? nil : integer('gpu', gpu)
    raise ArgumentError, 'GPU index must be nonnegative' if gpu_index&.negative?
    @gpu_index = gpu_index
    @max_output_tokens = integer('max-output-tokens', max_output_tokens) if max_output_tokens
    raise ArgumentError, 'max-output-tokens must be positive' if @max_output_tokens && !@max_output_tokens.positive?
    @default_seed = integer('seed', seed) if seed
    sessions = integer('cache-sessions', cache_sessions)
    raise ArgumentError, 'cache-sessions must be positive' unless sessions.positive?
    storage = cache_storage.to_sym
    raise ArgumentError, 'cache-storage must be file or ram' unless %i[file ram].include?(storage)
    budget = integer('cache-size', cache_size)
    raise ArgumentError, 'cache-size must be nonnegative' if budget.negative?
    @sampling_options = {temperature: temperature, reasoning_temperature: reasoning_temperature, top_p: top_p, min_p: min_p,
                         presence_penalty: presence_penalty, repetition_penalty: repetition_penalty}
                        .compact.transform_values { |v| Float(v) }
    @sampling_options[:top_k] = integer('top-k', top_k) if top_k
    @reasoning = parse_reasoning(reasoning)
    model_path = Models.resolve(model)
    @model = Model.new(model_path)
    if @parallel > 1 && draft && draft != false
      raise ArgumentError, '--parallel > 1 with --draft is not supported yet'
    end
    draft_path = Models.resolve_draft(draft)
    @draft_model = draft_path ? DSparkModel.new(draft_path, target: @model) : nil
    if @draft_model && @draft_p_min.positive? && !@draft_model.has_confidence_head?
      raise ArgumentError, 'DSpark draft has no confidence head: set --draft-p-min 0'
    end
    @prefill_batch = MemoryBudget.prefill_batch
    @context_size = MemoryBudget.resolve(@model, requested_context, gpu_index: gpu_index, batch: @prefill_batch,
                                         kv_type: @kv_type, draft: @draft_model, draft_target: @model,
                                         draft_width: @draft_width, slots: @parallel)
    @defaults = Sampling.new(reasoning: @reasoning, defaults: @model.sampling_defaults, **@sampling_options)
    @model_id = model_id || @model.name || File.basename(model_path, '.gguf')
    @vocab = Vocab.open(model_path)
    @specials = Vocab.specials(@vocab)
    @special_ids = @specials.to_h { |id, text, _| [text, id] }
    begin
      @images = mmproj_path ? Images.new(mmproj_path, @vocab, @model.embedding_length) : nil
    rescue StandardError
      Vocab.close(@vocab)
      @vocab = nil
      raise
    end
    @cache = PromptCache.new(@model, @vocab, @context_size, special_ids: @special_ids, gpu_index: gpu_index,
                             sessions: sessions, ram_mib: budget, storage: storage, prefill_batch: @prefill_batch,
                             kv_type: @kv_type, draft: @draft_model, draft_width: @draft_width,
                             draft_p_min: @draft_p_min, images: @images, slots: @parallel)
  end

  # Number of resident conversation slots and OpenAI parallel limit.
  def parallel = @parallel || 1

  def properties
    {model_path: File.basename(@model.path),
     modalities: {vision: !!@images, audio: false, video: false},
     chat_template: @model.chat_template,
     chat_template_caps: {reasoning_effort_levels: Sampling::EFFORTS},
     kv_type: @kv_type,
     default_generation_settings: {n_ctx: @context_size, params: {reasoning_effort: @reasoning, seed: @default_seed || -1,
       n_predict: @max_output_tokens || -1, temperature: @defaults.temperature, reasoning_temperature: @defaults.reasoning_temperature,
       top_k: @defaults.top_k, top_p: @defaults.top_p, min_p: @defaults.min_p,
       presence_penalty: @defaults.presence_penalty, repeat_penalty: @defaults.repetition_penalty}}}
  end

  Prepared = Struct.new(:ids, :sampling, :conversation, :images, keyword_init: true) do
    def prompt_tokens = ids.size
  end

  def prepare(request)
    data = request.data
    if request.chat
      kwargs = data.fetch('chat_template_kwargs', {})
      raise ArgumentError, 'expected a chat_template_kwargs object' unless kwargs.is_a?(Hash)
      effort = @reasoning
      effort = data['reasoning_effort'] if data['reasoning_effort']
      effort = kwargs['reasoning_effort'] if kwargs.key?('reasoning_effort')
      sampling = Sampling.new(reasoning: effort, defaults: @model.sampling_defaults, **@sampling_options.merge(request.sampling))
      conversation = Chat.new(data['messages'], data.fetch('tools', []), choice: data.fetch('tool_choice', 'auto'))
      text = conversation.prompt(sampling)
      # Reject images before tokenizing when there is no projector (the
      # request never loads an image or pays for the prompt tokenization).
      raise ArgumentError, 'images need a server started with --mmproj' if conversation.has_images? && !@images
      ids = Vocab.tokens(@vocab, text, true, false)
      if conversation.has_images?
        images = conversation.images.map { |image| Chat.image_bytes(image) }
        ids, pending = with_images(ids, images)
      else
        pending = {}
      end
    else
      sampling = Sampling.new(reasoning: @reasoning, defaults: @model.sampling_defaults, **@sampling_options.merge(request.sampling))
      text = data['prompt']
      raise ArgumentError, 'expected a nonempty text prompt' unless text.is_a?(String) && !text.empty?
      ids = Vocab.tokens(@vocab, text, true, false)
      conversation = nil
      pending = {}
    end
    raise ArgumentError, "prompt has #{ids.size} tokens but the context holds #{@context_size}" if ids.size > @context_size
    Prepared.new(ids: ids, sampling: sampling, conversation: conversation, images: pending)
  end

  def complete(prepared, request, limit, timings)
    return ['length', 0] if limit && limit <= 0
    ids = prepared.ids
    sampling = prepared.sampling
    conversation = prepared.conversation
    header_id = @special_ids['<|message_model|>']
    think_id = @special_ids['<|content_thinking|>']
    text_id = @special_ids['<|content_text|>']
    tool_id = @special_ids['<|content_invoke_tool_json|>']
    end_id = @special_ids['<|end_message|>']
    state = :between
    field = nil
    output = nil
    tool_bytes = nil
    calls = 0
    flush = lambda do
      output&.finish
      output = nil
    end
    start_output = lambda do |new_field|
      flush.call
      field = new_field
      output = Citri::OpenAI::Output.new(request.stops) { |piece| yield field, piece }
    end
    with_images_of(prepared) do
      catch(:stop) do
        options = {sampling: sampling, seed: request.seed, reuse: request.reuse, key: request.cache_key,
                   timings: timings}
        options[:slot] = request.slot if request.respond_to?(:slot) && !request.slot.nil?
        @cache.generate(ids, limit, **options) do |id|
          if id == header_id
            state = :header_name
            sampling.thinking = false
          elsif id == think_id
            start_output.call(:reasoning_content)
            state = :thinking
            sampling.thinking = true
          elsif id == text_id
            start_output.call(:content)
            state = :content
            sampling.thinking = false
          elsif id == tool_id
            flush.call
            field = nil
            tool_bytes = +''.b
            state = :tool
            sampling.thinking = false
          elsif id == end_id
            if state == :tool && tool_bytes
              body = tool_bytes.force_encoding(Encoding::UTF_8).scrub
              call = conversation&.parse_call(body)
              if call
                yield :tool_calls, [call.merge(index: calls)]
                calls += 1
              else
                start_output.call(:content)
                output.write(body)
              end
              tool_bytes = nil
            end
            flush.call
            field = nil
            state = :between
            sampling.thinking = false
          elsif state == :tool
            tool_bytes << Vocab.piece(@vocab, id)
          elsif state == :thinking || state == :content
            unless output.write(Vocab.piece(@vocab, id))
              output = nil
              throw :stop
            end
          end
        end
      end
    end
    flush.call
    reason = if limit && timings.predicted_n == limit
               'length'
             elsif calls.positive?
               'tool_calls'
             else
               'stop'
             end
    [reason, @cache.cached_tokens]
  end

  def prompt_cache = @cache

  def close
    @cache&.close
    @cache = nil
    @images&.close
    @images = nil
    Vocab.close(@vocab) if @vocab
    @vocab = nil
  end

  private

  # Each <|unused_200054|> of an image part becomes that image's tokens
  # (negative IDs, see Images), in order; the surrounding special tokens
  # (<|content_image|>, <|end_message|>, ...) stay as ordinary text tokens.
  def with_images_of(prepared)
    return yield unless @images && !prepared.images.empty?
    @images.with(prepared.images) { yield }
  end

  def with_images(ids, images)
    raise ArgumentError, 'image markers do not match the images' unless ids.count(Images::TOKEN) == images.size
    pending = {}
    expanded = images.map do |bytes|
      index, tokens = @images.ids(bytes)
      pending[index] = bytes
      tokens
    end
    [ids.flat_map { |id| id == Images::TOKEN ? expanded.shift : id }, pending]
  end

  def integer(name, value)
    value.is_a?(Integer) ? value : Integer(value, 10)
  rescue ArgumentError, TypeError
    raise ArgumentError, "#{name} must be an integer"
  end

  # CLI values arrive as strings; numeric strings become floats for the template.
  def parse_reasoning(value)
    return Sampling::DEFAULT_EFFORT if value.nil?
    if value.is_a?(String)
      stripped = value.strip
      return stripped if Sampling::EFFORT_LEVELS.key?(stripped)
      begin
        Float(stripped)
      rescue ArgumentError
        raise ArgumentError, "Unknown reasoning_effort: #{value}"
      end
    elsif value.is_a?(Numeric)
      Float(value)
    else
      raise ArgumentError, "Unknown reasoning_effort: #{value}"
    end
  end
end

module Citri::Engine::Inkling2
  # Entry point for `citri -e Inkling2`. The RDNA3/RDNA4 implementation lives
  # in RX7900XTX.
  def self.new(**options) = RX7900XTX.new(**options)
  def self.valid_options = RX7900XTX.valid_options
end
