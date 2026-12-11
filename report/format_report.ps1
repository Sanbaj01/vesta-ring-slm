<#
Formats the report exported from the Claude Doc as a standard course report and saves a PDF.

  1. In the doc, click its name, then Export, then Word (.docx). Save it as report/report_export.docx.
  2. Run (PowerShell, Microsoft Word must be installed):
       powershell -ExecutionPolicy Bypass -File report/format_report.ps1 `
         -InDocx  "$PWD/report/report_export.docx" `
         -OutDocx "$PWD/report/report.docx" -OutPdf "$PWD/report/report.pdf"

Defaults: letter paper, 1-inch margins, 11 pt Calibri, single spacing, 9.5 pt tables,
figures 5 inches wide. It prints the page count and the page where the appendix starts.
Paths must be absolute (Word does not use the shell's working directory).
#>
param(
    [string]$InDocx,
    [string]$OutPdf,
    [string]$OutDocx,
    [double]$BodySize = 11,
    [double]$TableSize = 9.5,
    [double]$FigWidthIn = 5.0,
    [switch]$FloatFigures
)
$ErrorActionPreference = 'Stop'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($InDocx, $false, $false)
    # Letter paper, 1-inch margins
    $doc.PageSetup.PaperSize = 2
    foreach ($m in 'TopMargin', 'BottomMargin', 'LeftMargin', 'RightMargin') { $doc.PageSetup.$m = 72 }

    # Body text: 11 pt, single spacing, small gap after paragraphs
    $all = $doc.Content
    $all.Font.Name = 'Calibri'
    $all.Font.Size = $BodySize
    $all.ParagraphFormat.LineSpacingRule = 0
    $all.ParagraphFormat.SpaceBefore = 0
    $all.ParagraphFormat.SpaceAfter = 4

    # Headings by outline level
    foreach ($p in $doc.Paragraphs) {
        $lvl = $p.OutlineLevel
        if ($lvl -eq 1) { $p.Range.Font.Size = 15; $p.Range.Font.Bold = $true; $p.SpaceAfter = 2 }
        elseif ($lvl -eq 2) { $p.Range.Font.Size = 12.5; $p.Range.Font.Bold = $true; $p.SpaceBefore = 8; $p.SpaceAfter = 3; $p.KeepWithNext = $true }
        elseif ($lvl -eq 3) { $p.Range.Font.Size = 11.5; $p.Range.Font.Bold = $true; $p.SpaceBefore = 6; $p.SpaceAfter = 2 }
    }

    # Compact tables
    foreach ($t in $doc.Tables) {
        $t.Range.Font.Size = $TableSize
        $t.Range.ParagraphFormat.SpaceAfter = 0
        $t.Range.ParagraphFormat.SpaceBefore = 0
        $t.TopPadding = 1; $t.BottomPadding = 1; $t.LeftPadding = 4; $t.RightPadding = 4
    }

    # Figures: fixed width, aspect ratio kept
    foreach ($s in $doc.InlineShapes) {
        $s.LockAspectRatio = -1
        $s.Width = $FigWidthIn * 72
        $s.Range.ParagraphFormat.SpaceAfter = 0
        $s.Range.ParagraphFormat.Alignment = 1
    }

    if ($FloatFigures) {
        # Wrap each figure and its caption line in a borderless one-column table, then float the
        # table to the top of the page where it falls, so body text fills the space below it
        # instead of leaving a gap (like a LaTeX [t] figure).
        $count = $doc.InlineShapes.Count
        for ($i = $count; $i -ge 1; $i--) {
            $s = $doc.InlineShapes.Item($i)
            $para = $s.Range.Paragraphs.Item(1)
            $caption = $para.Next(1)
            $rng = $doc.Range($para.Range.Start, $caption.Range.End)
            $t = $rng.ConvertToTable(1, 2, 1)
            $t.Borders.Enable = 0
            $t.Range.ParagraphFormat.Alignment = 1
            $t.Range.ParagraphFormat.SpaceAfter = 0
            $t.Cell(2, 1).Range.Font.Size = 8.5
            $t.Cell(2, 1).Range.Font.Italic = $true
            $t.Rows.WrapAroundText = -1
            $t.Rows.RelativeVerticalPosition = 0
            $t.Rows.VerticalPosition = -999999
            $t.Rows.RelativeHorizontalPosition = 0
            $t.Rows.HorizontalPosition = -999995
            $t.Rows.DistanceBottom = 10
            $t.Rows.DistanceTop = 0
            $t.Rows.AllowOverlap = 0
        }
    }

    $doc.Repaginate()
    $pages = $doc.ComputeStatistics(2)
    $appendixPage = $null
    $find = $doc.Content
    if ($find.Find.Execute('Appendix: AI use')) { $appendixPage = $find.Information(3) }
    "pages=$pages appendix_starts_on=$appendixPage words=$($doc.ComputeStatistics(0))"

    if ($OutDocx) { $doc.SaveAs2($OutDocx, 16) }
    $doc.SaveAs2($OutPdf, 17)
    $doc.Close($false)
}
finally {
    $word.Quit()
}
