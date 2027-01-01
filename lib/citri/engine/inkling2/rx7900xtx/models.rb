require_relative 'base'

class Citri::Engine::Inkling2::RX7900XTX
  # Models named by -m, fetched from the Hugging Face Hub into its cache.
  module Models
    REPO = 'ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF'.freeze
    MMPROJ = 'mmproj-Inkling-2-Mini-BF16.gguf'.freeze
    DRAFT = 'dspark-Inkling-2-Mini-Q8_0.gguf'.freeze
    PRESETS = {
      'ista:iq3s' => 'Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf',
      'ista:iq3xxs' => 'Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf',
      'ista:q2kxl' => 'Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf',
      'ista:iq2s' => 'Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf'
    }.freeze
    DEFAULT = 'ista:iq3s'.freeze
    DRAFT_PRESET = 'ista:dspark'.freeze
    MMPROJ_PRESET = 'ista:mmproj'.freeze

    module_function

    # Returns the local path of the target GGUF.
    def resolve(model)
      file = PRESETS[model]
      return Citri::HFCache.fetch(REPO, file) if file
      raise ArgumentError, "model not found: #{model} (presets: #{PRESETS.keys.join(', ')})" unless File.file?(model)
      model
    end

    # Returns the local path of the DSpark draft GGUF: nil/false disables the
    # draft (the default, preserving the non-speculative path), true or
    # 'ista:dspark' takes the DSpark preset (single file, no shard) from the
    # Hugging Face cache, and any other string must be a local GGUF.
    def resolve_draft(spec)
      return nil if spec.nil? || spec == false || spec == ''
      return Citri::HFCache.fetch(REPO, DRAFT) if spec == true || spec == DRAFT_PRESET
      path = spec.to_s
      raise ArgumentError, "draft file not found or not a GGUF path: #{path}" unless File.file?(path)
      path
    end

    # Returns the local path of the vision projector GGUF: nil/false/'' keeps
    # vision off (the default), true or 'ista:mmproj' fetches Models::MMPROJ
    # from the model's Hugging Face repository, and any other string must be a
    # local GGUF.
    def resolve_mmproj(spec)
      return nil if spec.nil? || spec == false || spec == ''
      return Citri::HFCache.fetch(REPO, MMPROJ) if spec == true || spec == MMPROJ_PRESET
      path = spec.to_s
      raise ArgumentError, "mmproj file not found: #{path}" unless File.file?(path)
      path
    end
  end
end
