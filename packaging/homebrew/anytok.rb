class Anytok < Formula
  desc "Ultra-fast 100% local LLM & RAG token counter, multimodal X-Ray, MCP server, and budget fitter"
  homepage "https://github.com/mbathe/anytok"
  url "https://github.com/mbathe/anytok/archive/refs/tags/v0.10.1.tar.gz"
  license "MIT"
  head "https://github.com/mbathe/anytok.git", branch: "main"

  depends_on "rust" => :build

  def install
    system "cargo", "install", *std_cargo_args(path: "crates/anytok-cli")
  end

  test do
    output = shell_output("#{bin}/anytok count --raw - -m openai/gpt-4o --json", "Hello world!")
    assert_match "\"raw_tokens\": 3", output
  end
end
