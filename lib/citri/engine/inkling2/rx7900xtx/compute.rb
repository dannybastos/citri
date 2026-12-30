require_relative 'base'
require_relative 'native'

class Citri::Engine::Inkling2::RX7900XTX
  module Compute
    OUT_OF_DEVICE_MEMORY = -2

    def self.check(status)
      raise 'GPU memory is full: lower --context-size' if status == OUT_OF_DEVICE_MEMORY
      raise "Vulkan returned #{status}" unless status.zero?
      nil
    end

    # Host staging slices after compact_staging: only the recorded ranges stay.
    def self.read(ctx, word_offset, bytes)
      Compute.transfer_address(ctx, word_offset * 4, bytes)[0, bytes]
    end

    def self.write(ctx, word_offset, data)
      Compute.transfer_address(ctx, word_offset * 4, data.bytesize)[0, data.bytesize] = data
    end
  end
end
