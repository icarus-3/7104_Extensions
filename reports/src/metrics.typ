// All live results are derived from the current run by reproduce/aggregate.py.
#let data = json("results.json")
#let d = data.student
#let t = data.teacher
#let r = data.receive
#let a = d.registered
#let f = r.formal
#let ratio(row, field: "full_pass") = str(row.at(field)) + "/" + str(row.n)
#let interval(row) = str(row.ci.first()) + "%–" + str(row.ci.last()) + "%"
#let fmt(n) = if n == none { "—" } else { str(n) }
#let tag(s) = text(size: 8.4pt, weight: "bold", fill: rgb("#1d4ed8"), s)
#let scores(ds, zh) = {
  let tr(en, cn) = if zh {cn} else {en}
  let cols = if ds { (1.9fr, .8fr, .7fr, .7fr, .7fr, .8fr, 1fr) } else { (1.5fr,.7fr,.8fr,.8fr,.7fr,.8fr,.7fr,1.1fr) }
  let head = if ds {
    (tr("Suite","评测组"), "n", tr("Gates","绕杆"), tr("Goal","进球"), tr("Hold","站稳"), tr("Full","全通过"), "95% CI")
  } else {
    (tr("Split","种子分组"), "n", tr("Entry","入区"), tr("Kick","区内触球"), tr("Goal","进球"), tr("Strict","严格成功"), tr("Fall","跌倒"), "95% CI")
  }
  let rows = if ds {
    ((tr("Primary*","主组*"), d.holdout_96), (tr("Historical","历史扰动"), d.historical_holdout_96),
     (tr("Multi-axis","多轴扰动"), d.multi_axis_holdout_96), (tr("High impulse","大冲量"), d.high_impulse_holdout_32),
     (tr("Registered total","注册组合计"), a), (tr("Excluding primary","除主组外"), d.other224),
     (tr("Regression","回归"), d.regression), (tr("Random starts","随机起点"), d.unseen_generalized_128),
     (tr("Single strong push","单次强扰动"), d.extreme_stress_64))
  } else {
    ((tr("Original","原始组"), r.original), (tr("Held","留出组"), r.held), (tr("Formal","正式集合计"), f),
     (tr("Development","开发组"), r.dev), (tr("Incl. development","含开发组合计"), r.all))
  }
  let body = rows.map(pair => {
    let (label, v) = pair
    if ds {
      (label, v.n, v.slalom_ok, v.goal_scored, v.stand_ok, v.full_pass, interval(v))
    } else {
      (label, v.n, v.controlled_entry, v.in_zone_kick, v.legal_goal, v.frontal_zone_goal, v.fell, interval(v))
    }
  }).flatten()
  set text(size: 8.25pt)
  set par(justify: false)
  table(columns: cols, stroke: none, inset: (x: 4pt, y: 4.2pt),
    align: (i,j) => if i == 0 { left } else { right },
    fill: (_,j) => if j == 0 {rgb("#1e3a5f")} else if j == (if ds {5} else {3}) {rgb("#d1fae5")} else if calc.odd(j) {rgb("#eff4fa")},
    ..head.map(x => text(weight:"bold",fill:white,x)), ..body.map(x=>[ #str(x)]))
}
