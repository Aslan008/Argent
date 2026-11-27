"""Tests for multi-language support in get_file_outline."""

from argent.tools.file_ops import get_file_outline, read_file


def test_cpp_outline(tmp_path):
    f = tmp_path / "Inprocessor.cpp"
    f.write_text(
        "#include <vector>\n"
        "namespace solver {\n"
        "class Inprocessor {\n"
        "public:\n"
        "    void simplify(int limit) {\n"
        "        if (limit > 0) {}\n"
        "    }\n"
        "};\n"
        "}\n"
        "int Inprocessor::run(int x) const {\n"
        "    return x;\n"
        "}\n",
        encoding="utf-8",
    )
    out = get_file_outline(str(f))
    assert "namespace solver" in out
    assert "class Inprocessor" in out
    assert "simplify(...)" in out
    assert "Inprocessor::run(...)" in out


def test_js_ts_rust_go_java_md_config_outlines(tmp_path):
    ts = tmp_path / "app.ts"
    ts.write_text(
        "export interface Config { ok: boolean }\n"
        "export async function runTask(x: number) {\n"
        "    return x;\n"
        "}\n"
        "const helper = (a: string) => a;\n",
        encoding="utf-8",
    )
    assert "interface Config" in get_file_outline(str(ts))
    assert "function runTask(...)" in get_file_outline(str(ts))
    assert "const helper(...)" in get_file_outline(str(ts))

    rs = tmp_path / "lib.rs"
    rs.write_text("pub struct Engine {}\npub async fn tick() {}\n", encoding="utf-8")
    assert "struct Engine" in get_file_outline(str(rs))
    assert "fn tick(...)" in get_file_outline(str(rs))

    go = tmp_path / "main.go"
    go.write_text("type Server struct {}\nfunc (s *Server) Start() {}\n", encoding="utf-8")
    assert "type Server struct" in get_file_outline(str(go))
    assert "func (s *Server) Start(...)" in get_file_outline(str(go))

    md = tmp_path / "README.md"
    md.write_text("# Title\n```py\n# comment\n```\n## Usage\n", encoding="utf-8")
    md_out = get_file_outline(str(md))
    assert "# Title" in md_out
    assert "## Usage" in md_out
    assert "# comment" not in md_out

    toml = tmp_path / "pyproject.toml"
    toml.write_text("[project]\nname = 'x'\n[tool.ruff]\n", encoding="utf-8")
    assert "[project]" in get_file_outline(str(toml))
    assert "[tool.ruff]" in get_file_outline(str(toml))


def test_unsupported_extension_reports_supported_list(tmp_path):
    f = tmp_path / "notes.txt"
    f.write_text("plain text\n", encoding="utf-8")
    out = get_file_outline(str(f))
    assert "not supported" in out.lower()
    assert ".cpp" in out


def test_cpp_truncation_suggests_outline(tmp_path, monkeypatch):
    monkeypatch.setattr("argent.config.get_model_size_category", lambda m: "tiny")
    f = tmp_path / "big.cpp"
    f.write_text("".join(f"int f{i}() {{ return {i}; }}\n" for i in range(600)), encoding="utf-8")
    out = read_file(str(f))
    assert "exceeds 400 lines" in out
    assert "get_file_outline" in out
