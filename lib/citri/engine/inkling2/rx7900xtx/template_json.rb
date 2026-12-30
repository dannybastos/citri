require_relative 'base'

class Citri::Engine::Inkling2::RX7900XTX
  # JSON and number formatting matching llama.cpp's Jinja engine (minja): raw
  # UTF-8 strings, Python repr for floats, and optional key sorting.
  module TemplateJson
    module_function

    def dump(value, sort_keys: false, item_sep: ', ', key_sep: ': ')
      case value
      when nil then 'null'
      when true then 'true'
      when false then 'false'
      when Integer then value.to_s
      when Float then float_json(value)
      when String then string(value)
      when Array
        "[#{value.map { |item| dump(item, sort_keys: sort_keys, item_sep: item_sep, key_sep: key_sep) }.join(item_sep)}]"
      when Hash
        pairs = value.map { |key, item| [key.to_s, item] }
        pairs = pairs.sort_by(&:first) if sort_keys
        items = pairs.map { |key, item| "#{string(key)}#{key_sep}#{dump(item, sort_keys: sort_keys, item_sep: item_sep, key_sep: key_sep)}" }
        "{#{items.join(item_sep)}}"
      else
        string(value.to_s)
      end
    end

    def string(value)
      out = +'"'.b
      value.to_s.each_byte do |byte|
        case byte
        when 0x22 then out << '\\"'
        when 0x5c then out << '\\\\'
        when 0x08 then out << '\\b'
        when 0x0c then out << '\\f'
        when 0x0a then out << '\\n'
        when 0x0d then out << '\\r'
        when 0x09 then out << '\\t'
        when 0x00..0x1f then out << format('\\u%04x', byte)
        else out << byte
        end
      end
      out << '"'
      out.force_encoding(Encoding::UTF_8)
    end

    def float_json(value)
      return 'NaN' if value.nan?
      return value.positive? ? 'Infinity' : '-Infinity' if value.infinite?
      python_float(value)
    end

    # A float as Python's repr() writes it: shortest round-trip digits, fixed
    # notation for 1e-4 <= |value| < 1e16 and d.ddde+XX outside that range.
    def python_float(value)
      number = Float(value)
      return 'nan' if number.nan?
      return number.positive? ? 'inf' : '-inf' if number.infinite?
      negative = number.negative? || (number.zero? && 1.0 / number < 0)
      magnitude = number.abs
      return negative ? '-0.0' : '0.0' if magnitude.zero?

      text = magnitude.to_s
      if text.include?('e')
        mantissa, exponent = text.split('e')
        exp10 = Integer(exponent)
        digits = mantissa.delete('.')
      else
        whole, fraction = text.split('.')
        fraction ||= ''
        if whole == '0'
          lead = fraction[/\A0*/].size
          digits = fraction[lead..]
          exp10 = -(lead + 1)
        else
          digits = whole + fraction
          exp10 = whole.size - 1
        end
      end
      digits = digits.sub(/0+\z/, '')
      digits = '0' if digits.empty?
      count = digits.size
      point = exp10 + 1
      out = negative ? '-' : ''
      if point > -4 && point <= 16
        if point <= 0
          out += '0.' + ('0' * -point) + digits
        elsif point >= count
          out += digits + ('0' * (point - count)) + '.0'
        else
          out += digits[0, point] + '.' + digits[point..]
        end
      else
        out += digits[0] + (count > 1 ? '.' + digits[1..] : '') +
               format('e%<sign>s%<digit>02d', sign: exp10.negative? ? '-' : '+', digit: exp10.abs)
      end
      out
    end
  end
end
