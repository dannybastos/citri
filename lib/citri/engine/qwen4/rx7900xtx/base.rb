module Citri
  module Engine
    module Qwen4
      # Qwen4-35B-A3B on RDNA3/RDNA4 Radeons (RX 7900 XTX target) through
      # Vulkan. Defined in rx7900xtx.rb; its parts nest here.
      class RX7900XTX
        ROOT = File.expand_path('../../../../..', __dir__)
      end
    end
  end
end
