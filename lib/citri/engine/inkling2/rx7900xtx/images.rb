require_relative 'base'
require 'digest'
require 'etc'
require_relative 'native'
require_relative 'gguf'

class Citri::Engine::Inkling2::RX7900XTX
  # Images in prompts and the llama.cpp mtmd projector (inkling2v) for
  # Inkling-2-Mini. The chat template renders an image part as
  # <|content_image|><|unused_200054|>: <|content_image|> is the token before
  # the image rows (mtmd's img_beg) and <|unused_200054|> (TOKEN, the
  # processor's image_token) is replaced by the image's tokens.
  #
  # Each image token has a negative ID derived from the image's SHA-256, so
  # the same image has the same IDs in every request (and across restarts),
  # different images never share them, and prompt reuse compares images by
  # content.
  class Images
    TOKEN = 200054 # <|unused_200054|>: image_token of Inkling2Processor
    SPAN = 1 << 16 # the most tokens one image may have
    # Bits of the digest in an image's index: IDs stay within 64 bits.
    INDEX_BITS = 46
    # Images whose positions the table keeps; the oldest go first, and come
    # back with the same IDs when a request sends them again.
    POSITIONS_KEPT = 1024
    # Metadata of the mmproj-Inkling-2-Mini-BF16.gguf projector (inkling2v):
    # ViT 1024 wide, 23 layers, patch 20, merge 2, 640x640 position grid and a
    # 2304-wide projection into the text model's residual stream.
    SHAPE = {
      'has_vision_encoder' => 1,
      'vision.projector_type' => 'inkling2v',
      'vision.embedding_length' => 1024,
      'vision.block_count' => 23,
      'vision.patch_size' => 20,
      'vision.spatial_merge_size' => 2,
      'vision.projection_dim' => 2304,
      'vision.image_size' => 640
    }.freeze
    Image = Struct.new(:index, :positions, :n_pos, :count, :embeddings)

    def self.image?(id) = id.negative?
    def self.plain(ids) = ids.map { |id| id.negative? ? TOKEN : id }

    # Raises unless mmproj is an Inkling2 vision projector.
    def self.check(mmproj)
      meta = begin
        GGUF.new(mmproj).metadata
      rescue Errno::ENOENT
        raise ArgumentError, "mmproj file not found: #{mmproj}"
      rescue EOFError, RuntimeError, ArgumentError, NoMethodError
        raise ArgumentError, "#{File.basename(mmproj)} is not an Inkling2 vision projector"
      end
      return true if SHAPE.all? { |key, value| meta["clip.#{key}"] == value }
      raise ArgumentError, "#{File.basename(mmproj)} is not an Inkling2 vision projector"
    end

    attr_reader :mmproj, :width

    # Opens the projector mapped from its file on the CPU (mtmd's CPU context,
    # as Qwen4's tokenize context): tokenizing and encoding do not take GPU
    # memory. The vocabulary model is the text model's llama_model (vocab-only).
    def initialize(mmproj, vocab, width, threads: Etc.nprocessors)
      self.class.check(mmproj)
      unless width == SHAPE['vision.projection_dim']
        raise ArgumentError, "projector projects to #{SHAPE['vision.projection_dim']} floats per token, not #{width}"
      end
      @mmproj, @vocab, @width, @threads = mmproj, vocab, width, threads
      @handle = Vision.native_open(mmproj, vocab, width, threads, nil)
      @by_index = {}
      @lock = Mutex.new
      @encode_lock = Mutex.new
      @active = Hash.new(0)
    end

    # What a saved session depends on beside the text model: the projector
    # file (images are encoded by it and the embeddings go into the K/V).
    def fingerprint
      "#{File.basename(@mmproj)} #{File.size(@mmproj)} #{Digest::SHA256.hexdigest(File.binread(@mmproj, 4 << 20))}"
    end

    # The image's index (see with) and the token IDs that stand for it.
    # Tokenizing decodes and resizes the image; it does not encode it.
    def ids(bytes)
      index = Digest::SHA256.digest(bytes).unpack1('Q>') >> (64 - INDEX_BITS)
      image = @lock.synchronize do
        known = @by_index.delete(index) || begin
          positions, n_pos = Vision.tokenize(@handle, bytes)
          count = positions.bytesize / 12
          raise ArgumentError, 'image has too many tokens' if count >= SPAN
          raise ArgumentError, 'image has no tokens' unless count.positive?
          Image.new(index, positions.unpack('L*').each_slice(3).to_a, n_pos, count)
        end
        @by_index[index] = known
        while @by_index.size > POSITIONS_KEPT
          oldest = @by_index.keys.find { |key| @active[key].zero? } or break
          @by_index.delete(oldest)
        end
        known
      end
      [index, Array.new(image.count) { |i| -(1 + index * SPAN + i) }]
    end

    # Runs the block with a request's images ({index => bytes}, from ids)
    # available to encode. Each request/thread keeps its own pending map so
    # concurrent requests (parallel > 1/multi-slot) do not overwrite each
    # other; the embeddings of each image are dropped when its last request
    # ends.
    def with(pending)
      key = thread_key
      stack = (Thread.current[key] ||= [])
      stack.push(pending)
      @lock.synchronize { pending.each_key { |index| @active[index] += 1 } }
      yield
    ensure
      stack&.pop
      Thread.current[key] = nil if stack&.empty?
      if pending
        @lock.synchronize do
          pending.each_key do |index|
            @active[index] -= 1
            @active.delete(index) if @active[index] <= 0
            @by_index[index]&.embeddings = nil if @active[index].to_i <= 0
          end
        end
      end
    end

    # Encodes the images whose tokens are in ids from position from and that
    # are not encoded yet. Returns how many. Serialized on the shared mtmd
    # context; each request sees only its own pending bytes.
    def encode(ids, from = 0)
      indices = ids.drop(from).select(&:negative?).map { |id| (-id - 1) / SPAN }.uniq
      pending = current_pending
      todo = indices.map do |index|
        image = @lock.synchronize { @by_index.fetch(index) { raise KeyError, 'the image is no longer known' } }
        next if image.embeddings
        bytes = pending&.[](index) or raise KeyError, 'the request did not send this image'
        [image, bytes]
      end.compact
      @encode_lock.synchronize do
        todo.each do |image, bytes|
          next if image.embeddings
          embeddings, = Vision.encode(@handle, bytes)
          raise 'the encoder gave a different token count' unless embeddings.bytesize == image.count * @width * 4
          @lock.synchronize { image.embeddings = embeddings }
        end
      end
      todo.size
    end

    def fetch(id)
      n = -id - 1
      @lock.synchronize do
        [@by_index.fetch(n / SPAN) { raise KeyError, 'the image is no longer known' }, n % SPAN]
      end
    end

    # The embedding row of one image token (encode first): the text model's
    # hidden width, already in the residual stream (not normalized again).
    def row(id)
      n = -id - 1
      @lock.synchronize do
        image = @by_index.fetch(n / SPAN) { raise KeyError, 'the image is no longer known' }
        raise 'the image is not encoded' unless image.embeddings
        image.embeddings.byteslice((n % SPAN) * @width * 4, @width * 4)
      end
    end

    def close
      Vision.close(@handle) if @handle
      @handle = nil
    end

    private

    def thread_key = :"citri_images_pending_#{object_id}"

    def current_pending
      stack = Thread.current[thread_key]
      stack && stack.last
    end
  end
end
