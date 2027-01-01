require 'minitest/autorun'
require 'open3'
require 'socket'
require 'json'
require 'tmpdir'
require_relative '../lib/citri/engine/inkling2/engine'

# US-04.5 / T-04.5.1..T-04.5.3 — scripts de ops do Inkling2 em
# ~/iaEngines/ops/citri-ops (fora do repositório, escrita autorizada pelo
# Arquiteto): autorização/estrutura, serve/build/stop/smoke coerentes com o
# ambiente local (~/iaModels/citron, dspark, mmproj, R9700) e evidência do
# smoke real.
class Inkling2OpsScriptsTest < Minitest::Test
  CANDIDATES = [ENV['CITRI_META_ROOT'], File.expand_path('../..', Dir.pwd), '/home/deck/workspaces/citri'].compact
  ROOT = CANDIDATES.find { |d| File.directory?(File.join(d, 'documentacao')) } || CANDIDATES.first
  EVID = File.join(ROOT, 'evidencias/EP-04')
  OPS = File.expand_path(ENV['CITRI_OPS_DIR'] || '~/iaEngines/ops/citri-ops')
  SCRIPTS = %w[serve-inkling2.sh build-inkling2.sh stop.sh smoke.sh].freeze

  def run_script(name, *args, env: {}, chdir: OPS)
    Open3.capture3(env, File.join(OPS, name), *args, chdir: chdir)
  end

  def test_t0451_ops_directory_authorization_and_structure
    assert File.directory?(OPS), "ops ausente: #{OPS}"
    assert File.writable?(OPS), "ops não gravável: #{OPS}"
    assert File.file?(File.join(OPS, 'common.sh'))
    assert File.file?(File.expand_path('../common.sh', OPS))
    log = File.join(EVID, 'T-04.5.1-green.log')
    assert File.file?(log), 'T-04.5.1: falta confirmação em evidencias/EP-04/T-04.5.1-green.log'
    text = File.read(log)
    assert_match(/authorization=explicit/, text)
    assert_match(/ops_dir=#{Regexp.escape(OPS)}/, text)
    assert_match(/writable=yes/, text)
    assert_match(/common_sh=ok/, text)
  end

  def test_t0452_ops_scripts_present_executable_and_syntax
    SCRIPTS.each do |name|
      path = File.join(OPS, name)
      assert File.file?(path), "script ausente: #{path}"
      assert File.executable?(path), "script não executável: #{path}"
      out, err, st = Open3.capture3('bash', '-n', path)
      assert st.success?, "bash -n falhou em #{name}: #{out}#{err}"
    end
    serve = File.read(File.join(OPS, 'serve-inkling2.sh'))
    assert_includes serve, 'Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf'
    assert_includes serve, 'dspark-Inkling-2-Mini-Q8_0.gguf'
    assert_includes serve, 'mmproj-Inkling-2-Mini-BF16.gguf'
    assert_includes serve, '--engine Inkling2'
    assert_includes serve, '--parallel'
    assert_includes serve, '--kv-type'
    build = File.read(File.join(OPS, 'build-inkling2.sh'))
    assert_includes build, 'rake compile'
    stop = File.read(File.join(OPS, 'stop.sh'))
    assert_includes stop, 'Inkling2'
    assert_includes stop, 'Qwen4/RX7900XTX'
    smoke = File.read(File.join(OPS, 'smoke.sh'))
    assert_includes smoke, 'inkling2'
    assert_includes smoke, 'none'
  end

  def test_t0452_serve_inkling2_check_resolves_the_local_environment
    out, err, st = run_script('serve-inkling2.sh', '--check', env: { 'HOST' => '127.0.0.1', 'PORT' => '18080' })
    assert st.success?, "serve --check falhou: #{out}#{err}"
    cmd = out.lines.last.to_s
    assert_includes cmd, '--engine Inkling2'
    assert_includes cmd, '--listen 127.0.0.1:18080'
    assert_includes cmd, 'Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf'
    assert_includes cmd, '--draft'
    assert_includes cmd, 'dspark-Inkling-2-Mini-Q8_0.gguf'
    assert_includes cmd, '--mmproj'
    assert_includes cmd, 'mmproj-Inkling-2-Mini-BF16.gguf'
    assert_includes cmd, '--parallel 1'
    assert_includes cmd, '--kv-type q8_0'
    assert_includes cmd, '--slot-save-path'

    out, err, st = run_script('serve-inkling2.sh', '--check', env: { 'PARALLEL' => '2', 'DRAFT' => '1' })
    refute st.success?, "PARALLEL=2 com DRAFT=1 deveria falhar: #{out}#{err}"
    assert_match(/draft/i, out + err)
    assert_match(/parallel/i, out + err)

    out, err, st = run_script('serve-inkling2.sh', '--check', env: { 'PARALLEL' => '2', 'DRAFT' => '0', 'PORT' => '18081' })
    assert st.success?, "PARALLEL=2 DRAFT=0 falhou: #{out}#{err}"
    cmd = out.lines.last.to_s
    assert_includes cmd, '--parallel 2'
    refute_includes cmd, '--draft '
  end

  def test_t0452_build_inkling2_check
    out, err, st = run_script('build-inkling2.sh', '--check')
    assert st.success?, "build --check falhou: #{out}#{err}"
    assert_includes out, 'rake compile'
    assert_match(%r{citri-native-inkling2|build/inkling2}, out)
  end

  def test_t0452_stop_script_recognizes_both_engines_and_is_idempotent
    stop = File.read(File.join(OPS, 'stop.sh'))
    assert_match(/Inkling2/, stop)
    assert_match(%r{Qwen4/RX7900XTX}, stop)
    # Não executa stop.sh contra servidores reais aqui; a validação real do ciclo
    # start/stop acontece em T-04.5.3 (evidência).
    out, err, st = Open3.capture3('bash', '-n', File.join(OPS, 'stop.sh'))
    assert st.success?, err
  end

  def test_t0452_smoke_against_mock_inkling2_server
    server = MockCitri.new('inkling-2-mini', 'Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf')
    server.start
    Dir.mktmpdir do |dir|
      image = File.join(dir, 'red.png')
      File.binwrite(image, base64_png)
      out, err, st = run_script('smoke.sh', env: {
        'HOST' => '127.0.0.1', 'PORT' => server.port.to_s, 'TIMEOUT' => '10',
        'IMAGE' => image, 'EXPECT' => 'red', 'ENGINE' => 'auto'
      })
      assert st.success?, "smoke.sh falhou contra mock: #{out}#{err}"
      assert_includes out, 'smoke OK'
      assert_includes out, 'texto:'
      assert_includes out, 'visão:'
      chats = server.requests.select { |r| r[:path] == '/v1/chat/completions' }
      assert chats.all? { |r| r[:reasoning_effort] == 'none' },
             "Inkling2 deve receber reasoning_effort=none: #{server.requests.inspect}"
      assert server.requests.any? { |r| r[:path] == '/v1/chat/completions' && r[:has_image] == true }
    end
  ensure
    server&.stop
  end

  def test_t0452_smoke_against_mock_qwen4_server_keeps_reasoning_off
    server = MockCitri.new('qwen4-35b-a3b', 'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf')
    server.start
    Dir.mktmpdir do |dir|
      image = File.join(dir, 'red.png')
      File.binwrite(image, base64_png)
      out, err, st = run_script('smoke.sh', env: {
        'HOST' => '127.0.0.1', 'PORT' => server.port.to_s, 'TIMEOUT' => '10',
        'IMAGE' => image, 'EXPECT' => 'red'
      })
      assert st.success?, "smoke.sh falhou contra mock Qwen4: #{out}#{err}"
      chats = server.requests.select { |r| r[:path] == '/v1/chat/completions' }
      assert chats.all? { |r| r[:reasoning_effort] == 'off' },
             "Qwen4 deve receber reasoning_effort=off: #{server.requests.inspect}"
    end
  ensure
    server&.stop
  end

  def test_t0453_ops_validation_evidence
    log = File.join(EVID, 'T-04.5.3-green.log')
    assert File.file?(log), 'T-04.5.3: falta evidencias/EP-04/T-04.5.3-green.log'
    text = File.read(log)
    assert_includes text, 'smoke OK'
    assert_includes text, 'servidores Citri/Citron parados'
    assert_includes text, 'build OK'
    assert_includes text, '--check OK'
  end

  def base64_png
    # PNG 1x1 vermelho (sem dependências)
    ['89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de0000000c4944415408d763f8cfc000000301010018dd8db00000000049454e44ae426082'].pack('H*')
  end

  class MockCitri
    attr_reader :port, :requests

    def initialize(model_id, model_path)
      @model_id = model_id
      @model_path = model_path
      @requests = []
      @running = true
    end

    def start
      @server = TCPServer.new('127.0.0.1', 0)
      @port = @server.addr[1]
      @thread = Thread.new do
        while @running
          begin
            client = @server.accept
          rescue IOError, Errno::EBADF
            break
          end
          handle(client)
        end
      end
    end

    def stop
      @running = false
      begin
        @server&.close
      rescue StandardError
        nil
      end
      @thread&.join(2)
    end

    private

    def handle(client)
      request_line = client.gets
      return client.close unless request_line
      method, path, = request_line.split
      headers = {}
      while (line = client.gets) && line != "\r\n"
        key, value = line.split(':', 2)
        headers[key.downcase] = value.to_s.strip
      end
      body = client.read(headers['content-length'].to_i) if headers['content-length']
      json = body && !body.empty? ? JSON.parse(body) : {}
      reason = json['reasoning_effort']
      has_image = json['messages'].to_s.include?('image_url')
      @requests << { method: method, path: path, reasoning_effort: reason, has_image: has_image }
      status, payload = route(path, json, reason)
      text = JSON.generate(payload)
      client.write("HTTP/1.1 #{status} OK\r\nContent-Type: application/json\r\nContent-Length: #{text.bytesize}\r\nConnection: close\r\n\r\n#{text}")
    rescue StandardError => e
      begin
        payload = JSON.generate({ error: { message: e.message } })
        client.write("HTTP/1.1 500 OK\r\nContent-Type: application/json\r\nContent-Length: #{payload.bytesize}\r\nConnection: close\r\n\r\n#{payload}")
      rescue StandardError
        nil
      end
    ensure
      client.close unless client.nil? || client.closed?
    end

    def route(path, json, reason)
      inkling = @model_id.include?('inkling')
      expected = inkling ? 'none' : 'off'
      case path
      when '/v1/models'
        [200, { object: 'list', data: [{ id: @model_id, object: 'model' }] }]
      when '/props'
        [200, { model_path: @model_path, model_alias: @model_id, total_slots: 1 }]
      when '/v1/chat/completions'
        return [400, { error: { message: "unexpected reasoning_effort #{reason.inspect}" } }] if reason && reason != expected
        has_image = json['messages'].to_s.include?('image_url')
        content = has_image ? 'red' : 'OK'
        [200, { choices: [{ message: { role: 'assistant', content: content } }] }]
      else
        [404, { error: { message: "unknown #{path}" } }]
      end
    end
  end
end
