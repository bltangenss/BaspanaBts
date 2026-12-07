"""Use Word COM when the bundled Windows runtime has no LibreOffice.

Rasterization still runs the canonical documents/render_docx.py, with only its
DOCX-to-PDF conversion adapter replaced. No desktop LibreOffice is used.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import subprocess

RENDERER = Path("C:/Users/ASUS/.codex/plugins/cache/openai-primary-runtime/documents/26.1123.11515/skills/documents/render_docx.py")
BUNDLE = Path("C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies")


def word_pdf(doc_path, user_profile, convert_tmp_dir, stem, verbose):
    output = str(Path(convert_tmp_dir) / f"{stem}.pdf")
    env = {**os.environ, "COURSEWORK_DOCX": doc_path, "COURSEWORK_PDF": output}
    script = r'''
$ErrorActionPreference = 'Stop'
$wordApp = $null
$wordDocument = $null
try {
    $wordApp = New-Object -ComObject Word.Application
    $wordApp.Visible = $false
    $wordApp.DisplayAlerts = 0
    $readOnlyDocument = $env:COURSEWORK_READ_ONLY -eq '1'
    $wordDocument = $wordApp.Documents.Open($env:COURSEWORK_DOCX, $false, $readOnlyDocument)
    $wordDocument.Fields.Update() | Out-Null
    foreach ($toc in $wordDocument.TablesOfContents) { $toc.Update() }
    $wordDocument.Repaginate()
    foreach ($toc in $wordDocument.TablesOfContents) { $toc.UpdatePageNumbers() }
    if (-not $readOnlyDocument) { $wordDocument.Save() }
    $wordDocument.ExportAsFixedFormat($env:COURSEWORK_PDF, 17)
    Write-Output ('Word pages=' + $wordDocument.ComputeStatistics(2))
} finally {
    if ($null -ne $wordDocument) {
        $wordDocument.Close(0)
        [System.Runtime.InteropServices.Marshal]::ReleaseComObject($wordDocument) | Out-Null
    }
    if ($null -ne $wordApp) {
        $wordApp.Quit()
        [System.Runtime.InteropServices.Marshal]::ReleaseComObject($wordApp) | Out-Null
    }
}
'''
    result = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], env=env,
                            capture_output=True, text=True, timeout=180)
    if result.returncode or not Path(output).exists():
        raise RuntimeError(result.stdout + result.stderr)
    print(result.stdout.strip())
    return output, result.stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.environ["PATH"] = str(BUNDLE / "native/poppler/Library/bin") + os.pathsep + os.environ.get("PATH", "")
    spec = importlib.util.spec_from_file_location("coursework_renderer", RENDERER)
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    renderer.convert_to_pdf = word_pdf
    pages = renderer.rasterize(str(args.input.resolve()), str(args.output.resolve()), 120, verbose=True, emit_pdf=True)
    print(f"Rendered {len(pages)} pages")


if __name__ == "__main__":
    main()
