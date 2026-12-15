"""Vector floorplan preview in physical coordinates."""

from html import escape

from ..data.layout import lower_left


def render(graph, centers, output):
    lo, hi = graph.die.numpy()
    width, height = hi - lo
    unit = max(width, height) / 1200

    def rect(x, y, w, h, fill, stroke="none", title=""):
        return (
            f'<rect x="{x - lo[0]:.6g}" y="{hi[1] - y - h:.6g}" width="{w:.6g}" height="{h:.6g}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{unit * 0.65:g}">'
            f"<title>{escape(title)}</title></rect>\n"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        f.write(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width / unit:g}" height="{height / unit:g}">\n'
        )
        f.write(f"<title>{escape(graph.design)} macro placement</title>\n")
        f.write(rect(*lo, width, height, "#ece9e2"))
        f.write(rect(*graph.core[0], *(graph.core[1] - graph.core[0]), "#fcfbf7"))
        for x, y, x1, y1 in graph.obstacles:
            f.write(rect(x, y, x1 - x, y1 - y, "#b3b8bd"))
        for name, xy, wh in zip(
            graph.names, lower_left(graph, centers), graph.macro_sizes * (hi - lo) / 2
        ):
            f.write(rect(*xy, *wh, "#d9bd82", "#624d28", name))
        f.write("</svg>\n")
