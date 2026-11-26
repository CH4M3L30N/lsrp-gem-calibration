// Общий стиль документации методов подгонки

#let conf(title: none, doc) = {
  set document(title: title)
  set page(
    paper: "a4",
    margin: (x: 2.0cm, y: 2.5cm),
    numbering: "1",
    number-align: center,
  )
  set text(font: "New Computer Modern", size: 10pt, lang: "ru")
  set par(justify: true, leading: 0.65em)
  set heading(numbering: "1.1")

  show heading.where(level: 1): it => block(
    above: 1.5em, below: 1em,
    text(size: 18pt, weight: "bold", it),
  )
  show heading.where(level: 2): it => block(
    above: 1.2em, below: 0.6em,
    text(size: 14pt, weight: "bold", it),
  )
  show heading.where(level: 3): it => block(
    above: 0.9em, below: 0.4em,
    text(size: 11pt, weight: "bold", it),
  )

  show raw: set text(font: "DejaVu Sans Mono", size: 9pt)
  show raw.where(block: true): block.with(
    fill: luma(245),
    inset: 8pt,
    radius: 4pt,
    width: 100%,
  )

  show link: set text(fill: blue.darken(20%))

  doc
}

// Краткая шапка модуля (file → название класса → одно описание)
#let module-header(file: none, cls: none, descr: none) = block(
  fill: luma(240),
  inset: 8pt,
  radius: 4pt,
  width: 100%,
  [
    *Файл:* `#file` \
    *Класс:* `#cls` \
    *Назначение:* #descr
  ]
)

// Таблица параметров minuit
#let par-table(rows) = {
  table(
    columns: (auto, 1fr, auto, auto, auto),
    align: (left, left, center, center, center),
    stroke: 0.5pt + luma(180),
    table.header(
      [*Имя*], [*Смысл*], [*Старт*], [*Лимиты*], [*Fix*],
    ),
    ..rows.flatten()
  )
}
