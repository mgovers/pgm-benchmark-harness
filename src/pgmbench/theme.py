# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Light / dark theme shared by the reports, the overviews and the server's progress page."""

# Dark by default, light on request (button, remembered per browser in localStorage: the reports, overviews and
# the progress page share it when served by one pgmbench server). Colours are CSS variables, so inline styles
# use var(--good) etc. and follow the theme.
THEME_CSS = """:root{--bg:#16181c;--fg:#e3e6ea;--muted:#9aa0a6;--line:#30343a;--head:#22262c;--rule:#3a3f46;
--warnbg:#3a2a12;--good:#58d68d;--bad:#f1948a;--neutral:#b0b6bd;--link:#8ab4f8;color-scheme:dark}
:root[data-theme=light]{--bg:#fff;--fg:#222;--muted:#666;--line:#e5e5e5;--head:#f4f6f7;--rule:#ddd;
--warnbg:#fef5e7;--good:#1e8449;--bad:#c0392b;--neutral:#555;--link:#0645ad;color-scheme:light}
body{background:var(--bg);color:var(--fg)}a{color:var(--link)}
#themebtn{position:fixed;top:8px;right:12px;z-index:10;font-size:12px;cursor:pointer}"""

# in <head>: set the theme before the first paint (no light flash)
THEME_HEAD = "<script>document.documentElement.dataset.theme=localStorage.getItem('pgmbench-theme')||'dark'</script>"

# end of <body>: the toggle, and plotly figures restyled to the theme (they are generated in light colours)
THEME_BODY = r"""<button id=themebtn onclick="pgmTheme(document.documentElement.dataset.theme=='dark'?'light':'dark')">
</button><script>
function pgmTheme(t){
  document.documentElement.dataset.theme=t;
  try{localStorage.setItem('pgmbench-theme',t)}catch(e){}
  document.getElementById('themebtn').textContent=t=='dark'?'☀ light':'☾ dark';
  if(!window.Plotly)return;
  const d=t=='dark';
  for(const gd of document.querySelectorAll('.js-plotly-plot')){
    const u={paper_bgcolor:d?'#16181c':'#fff',plot_bgcolor:d?'#1f2329':'#E5ECF6',
             'font.color':d?'#e3e6ea':'#2a3f5f','legend.bgcolor':'rgba(0,0,0,0)'};
    for(const k of Object.keys(gd.layout||{}))
      if(/^[xy]axis\d*$/.test(k)){u[k+'.gridcolor']=d?'#343a42':'#fff';u[k+'.zerolinecolor']=d?'#4a515a':'#fff'}
    (gd.layout.updatemenus||[]).forEach((m,i)=>{u['updatemenus['+i+'].bgcolor']=d?'#2a2f36':'#f4f6f7';
      u['updatemenus['+i+'].font.color']=d?'#e3e6ea':'#2a3f5f'});
    Plotly.relayout(gd,u);
  }
}
window.addEventListener('load',()=>pgmTheme(document.documentElement.dataset.theme));
</script>"""
