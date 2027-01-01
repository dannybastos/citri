require 'tempfile'
require 'zlib'

# Shared helpers for the EP-03 vision tests (não é um teste).
module VisionFixture
  MMPROJ = ENV['CITRI_INKLING2_MMPROJ'] || File.expand_path('~/iaModels/citron/mmproj-Inkling-2-Mini-BF16.gguf')
  MODEL = ENV['CITRI_INKLING2_MODEL'] || File.expand_path('~/iaModels/citron/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf')

  module_function

  # A small valid RGB PNG (decodable by stb_image/mtmd).
  def png(width = 40, height = 40, rgb = [255, 0, 0])
    raw = (0...height).map do |_y|
      "\0".b + (0...width).map { |_x| rgb.pack('C3') }.join
    end.join
    chunk = lambda do |type, data|
      [data.bytesize].pack('N') + type + data + [Zlib.crc32(type + data)].pack('N')
    end
    "\x89PNG\r\n\x1a\n".b +
      chunk.call('IHDR', [width, height, 8, 2, 0, 0, 0].pack('NNCCCCC')) +
      chunk.call('IDAT', Zlib::Deflate.deflate(raw)) +
      chunk.call('IEND', ''.b)
  end

  # A different image (for prompt reuse tests): width/color differs and the
  # bytes are distinct.
  def png2(width = 80, height = 40)
    png(width, height, [0, 255, 0])
  end

  def data_url(bytes, mime = 'image/png')
    "data:#{mime};base64,#{[bytes].pack('m0')}"
  end

  def gguf_string(text)
    [text.bytesize].pack('Q<') + text
  end

  def gguf_value(type, value)
    case type
    when 4 then [value].pack('L<')
    when 6 then [value].pack('e')
    when 7 then [value ? 1 : 0].pack('C')
    when 8 then gguf_string(value)
    when 9
      element, values = value
      [element, values.size].pack('L<Q<') + values.map { |v| gguf_value(element, v) }.join
    else raise "unsupported test type #{type}"
    end
  end

  def write_gguf(metadata, tensors = [])
    Tempfile.create(['vision-test', '.gguf']) do |file|
      file.binmode
      file.write('GGUF' + [3, tensors.size, metadata.size].pack('L<Q<Q<'))
      metadata.each do |key, (type, value)|
        file.write(gguf_string(key) + [type].pack('L<') + gguf_value(type, value))
      end
      tensors.each do |name, dims, type|
        file.write(gguf_string(name) + [dims.size].pack('L<') + dims.pack('Q<*') + [type, 0].pack('L<Q<'))
      end
      file.write("\0" * ((32 - file.pos % 32) % 32))
      file.write("\0" * 64)
      file.flush
      yield file.path
    end
  end

  def mmproj_metadata(shape, over: {})
    meta = {'general.architecture' => [8, 'clip'], 'general.type' => [8, 'mmproj']}
    shape.each { |key, value| meta["clip.#{key}"] = value.is_a?(String) ? [8, value] : [4, value] }
    over.each do |key, value|
      if value.nil?
        meta.delete(key)
      else
        meta[key] = value.is_a?(String) ? [8, value] : [4, value]
      end
    end
    meta
  end
end
