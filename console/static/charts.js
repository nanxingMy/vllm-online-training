import { $, colors } from "./ui.js";
function color(i) {
  return colors[i] ?? "hsl(" + ((i * 137.508) % 360) + " 65% 42%)";
}
export function spark(values) {
  const a = values.map(Math.log10),
    low = Math.min(...a),
    range = Math.max(...a) - low || 1;
  const pts = a
    .map(
      (v, i) =>
        ((i * 104) / Math.max(1, a.length - 1)).toFixed(1) +
        "," +
        (29 - ((v - low) * 26) / range).toFixed(1),
    )
    .join(" ");
  return (
    '<svg width="106" height="32" aria-hidden="true"><polygon fill="#eeeaff" points="0,32 ' +
    pts +
    ' 104,32"/><polyline stroke="#7859ed" fill="none" stroke-width="1.45" points="' +
    pts +
    '"/></svg>'
  );
}
export function chart(s, d) {
  const series = s.layers.map((_, i) => d.rms.map((r) => Math.log10(r[i])));
  const lo = Math.floor(
    Math.min(
      ...series.map((a) => a.reduce((x, y) => Math.min(x, y), Infinity)),
    ),
  );
  const hi = Math.max(
    lo + 1,
    Math.ceil(
      Math.max(
        ...series.map((a) => a.reduce((x, y) => Math.max(x, y), -Infinity)),
      ),
    ),
  );
  const last = d.tokens.length - 1,
    px = (i) => 48 + (505 * i) / Math.max(1, last),
    py = (v) => 158 - (144 * (v - lo)) / (hi - lo);
  let svg = "";
  for (let v = lo; v <= hi; v += Math.max(1, Math.ceil((hi - lo) / 5))) {
    svg +=
      '<path d="M48 ' +
      py(v) +
      'H553" stroke="#e8e8f2"/><text x="4" y="' +
      (py(v) + 4) +
      '" fill="#6b7280" font-size="11">1e' +
      v +
      "</text>";
  }
  series.forEach((a, i) => {
    let points = "";
    const stride = Math.max(1, Math.ceil(a.length / 1500));
    for (let j = 0; j < a.length; j += stride)
      points += px(j) + "," + py(a[j]) + " ";
    svg +=
      '<polyline stroke="' +
      color(i) +
      '" stroke-width="1.6" fill="none" points="' +
      points +
      px(last) +
      "," +
      py(a[last]) +
      '"/>';
  });
  $("plot").innerHTML =
    svg +
    '<path id="cursor" stroke="#403957" stroke-dasharray="4 3"/><text x="48" y="178" fill="#686c84" font-size="11">0</text><text x="553" text-anchor="end" y="178" fill="#686c84" font-size="11">' +
    last +
    "</text>";
  function move(i) {
    $("scrub").value = i;
    $("cursor").setAttribute("d", "M" + px(i) + " 8V158");
    $("pos").textContent = "位置 " + i + " · Token ID " + d.tokens[i];
    $("values").innerHTML = s.layers
      .map(
        (l, j) =>
          '<span style="--c:' +
          color(j) +
          '">L' +
          l +
          " · " +
          d.rms[i][j].toFixed(3) +
          "</span>",
      )
      .join("");
  }
  $("scrub").max = last;
  $("scrub").oninput = (e) => move(+e.target.value);
  $("plot").onpointermove = (e) => {
    const r = $("plot").getBoundingClientRect();
    move(
      Math.max(
        0,
        Math.min(
          last,
          Math.round(
            ((((e.clientX - r.left) * 565) / r.width - 48) * last) / 505,
          ),
        ),
      ),
    );
  };
  move(last);
}
