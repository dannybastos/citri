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

    module_function

    # Returns the local path of the target GGUF.
    def resolve(model)
      file = PRESETS[model]
      return Citri::HFCache.fetch(REPO, file) if file
      raise ArgumentError, "model not found: #{model} (presets: #{PRESETS.keys.join(', ')})" unless File.file?(model)
      model
    end
  end
end
