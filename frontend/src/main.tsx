import React, { useState, useEffect, useMemo, useCallback } from "react";
import { createRoot } from "react-dom/client";
import {
  LayoutDashboard,
  ShoppingBag,
  ChartNoAxesColumnIncreasing,
  Layers,
  Barcode,
  Store,
  ArrowLeftRight,
  TrendingUp,
  CalendarDays,
  CalendarRange,
  Settings,
  PanelLeftClose,
  Menu,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Search,
  Download,
  RefreshCw,
  ArrowUpRight,
  ImageOff,
  ShieldCheck,
  X,
  LogOut,
  Package,
  Boxes,
  Wallet,
  ChartPie,
  Filter,
  CheckCircle2,
  AlertCircle,
  Clock,
  ExternalLink,
  Grid2X2,
  List,
  ArrowRight,
} from "lucide-react";
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  BarChart,
  Bar,
  Cell,
  PieChart,
  Pie,
} from "recharts";
import "./style.css";
type Row = Record<string, any>;
type Filters = Record<string, string>;
type Me = {
  authenticated: boolean;
  name?: string;
  role?: string;
  mode: string;
  csrf?: string;
};
type Meta = {
  mode: string;
  source: string;
  first_date: string;
  last_date: string;
  inventory_date: string | null;
  loaded_at: string;
  row_count: number;
  store_count: number;
  options: Record<string, any>;
  settings: { days: number; top: number; cards: number };
};
const navy = "#234F7D",
  teal = "#297D75",
  gold = "#BD8952";
const money = (v: any, dec = 0) =>
  v == null
    ? "—"
    : new Intl.NumberFormat("en-PK", {
        style: "currency",
        currency: "PKR",
        maximumFractionDigits: dec,
        minimumFractionDigits: dec,
      }).format(v);
const num = (v: any) =>
  v == null
    ? "—"
    : new Intl.NumberFormat("en-PK", { maximumFractionDigits: 2 }).format(v);
const pct = (v: any) => (v == null ? "—" : (v * 100).toFixed(2) + "%");
const short = (v: number) =>
  new Intl.NumberFormat("en", {
    notation: "compact",
    maximumFractionDigits: 1,
  }).format(v);
const dateText = (v: string) =>
  v
    ? new Date(v + "T00:00:00").toLocaleDateString("en-GB", {
        day: "numeric",
        month: "short",
        year: "numeric",
      })
    : "Unconfirmed";
const all = (v: string) => (v === "All" ? "" : v);
const todayRange = (meta: Meta, days: number) => {
  const d = new Date(meta.last_date + "T00:00:00Z");
  d.setUTCDate(d.getUTCDate() - days + 1);
  return [
    d.toISOString().slice(0, 10) < meta.first_date
      ? meta.first_date
      : d.toISOString().slice(0, 10),
    meta.last_date,
  ];
};
async function api<T>(path: string, opts: RequestInit = {}): Promise<T> {
  let r = await fetch("/api" + path, {
    credentials: "same-origin",
    ...opts,
    headers: { "Content-Type": "application/json", ...opts.headers },
  });
  if (!r.ok) {
    let j = await r.json().catch(() => ({ detail: r.statusText }));
    throw new Error(
      typeof j.detail === "string"
        ? j.detail
        : "Check the selected filters or configuration.",
    );
  }
  return r.json();
}
function query(path: string, f: Record<string, string | number> = {}) {
  return (
    path +
    "?" +
    new URLSearchParams(Object.entries(f).map(([k, v]) => [k, String(v)]))
  );
}
function useApi<T>(path: string | null) {
  const [loaded, mark] = useState(path),
    [data, set] = useState<T | null>(null),
    [err, E] = useState(""),
    [busy, B] = useState(false);
  useEffect(() => {
    if (!path) return;
    let live = true;
    mark(path);
    B(true);
    E("");
    set(null);
    api<T>(path)
      .then((x) => live && set(x))
      .catch((e) => live && E(e.message))
      .finally(() => live && B(false));
    return () => {
      live = false;
    };
  }, [path]);
  return loaded === path
    ? { data, err, busy }
    : { data: null, err: "", busy: true };
}
function State({
  busy,
  err,
  empty = false,
}: {
  busy: boolean;
  err: string;
  empty?: boolean;
}) {
  return busy ? (
    <div className="skeleton" role="status">
      <RefreshCw size={20} className="spin" /> Loading reporting data…
    </div>
  ) : err ? (
    <div className="notice error">
      <AlertCircle size={19} />
      {err}
    </div>
  ) : empty ? (
    <div className="notice">
      <Package size={20} /> No records match your filters.
    </div>
  ) : null;
}
function Metric({ label, value, caption, icon: Icon, accent = "blue" }: any) {
  return (
    <div className="metric">
      <div className="metric-top">
        <span>{label}</span>
        <span className={"metric-icon " + accent}>
          <Icon size={19} />
        </span>
      </div>
      <b>{value}</b>
      <small>{caption}</small>
    </div>
  );
}
function Card({ title, sub, children, action }: any) {
  return (
    <section className="panel">
      <div className="panel-head">
        <div>
          <h3>{title}</h3>
          {sub && <p>{sub}</p>}
        </div>
        {action}
      </div>
      {children}
    </section>
  );
}
function Select({ label, value, options, onChange }: any) {
  return (
    <label className="select">
      <span>{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        {options.map((o: any) =>
          typeof o === "string" ? (
            <option key={o}>{o}</option>
          ) : (
            <option key={o.value} value={o.value}>
              {o.label}
            </option>
          ),
        )}
      </select>
    </label>
  );
}
const esc = (s: any) => {
  let t = String(s ?? "");
  if (/^[=+\-@]/.test(t.trimStart()) && typeof s === "string") t = "'" + t;
  return '"' + t.replaceAll('"', '""') + '"';
};
function download(rows: Row[], columns: any[], name: string) {
  const csv = [
    columns.map((c) => esc(c.label)).join(","),
    ...rows.map((r) => columns.map((c) => esc(r[c.key])).join(",")),
  ].join("\r\n");
  const url = URL.createObjectURL(
    new Blob(["\uFEFF", csv], { type: "text/csv;charset=utf-8" }),
  );
  const a = document.createElement("a");
  a.href = url;
  a.download = name + ".csv";
  a.click();
  URL.revokeObjectURL(url);
}
const salesColumns = [
  { key: "store_name", label: "Store" },
  { key: "location_id", label: "Store ID" },
  {
    key: "sales_value",
    label: "Net sales (PKR)",
    format: (v: any) => money(v, 2),
  },
  { key: "asp", label: "ASP (PKR)", format: (v: any) => money(v, 2) },
  { key: "sold", label: "Net units", format: num },
];
function Table({ rows, columns, name, actions, exportable = true }: any) {
  return (
    <>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              {columns.map((c: any) => (
                <th key={c.key} className={c.format ? "right" : ""}>
                  {c.label}
                </th>
              ))}
              {actions&&<th>Actions</th>}
            </tr>
          </thead>
          <tbody>
            {rows.map((r: Row, i: number) => (
              <tr key={i}>
                {columns.map((c: any) => (
                  <td key={c.key} className={c.format ? "right number" : ""}>
                    {c.key==="image" ? <ReportPhoto src={r[c.key]} name="Product" kind="table-thumb"/> : c.format ? c.format(r[c.key]) : (r[c.key] ?? "—")}
                  </td>
                ))}
                {actions&&<td>{actions(r)}</td>}
              </tr>
            ))}
          </tbody>
        </table>
        {!rows.length && <p className="empty">No matching records</p>}
      </div>
      {exportable && rows.length > 0 && (
        <div className="table-footer">
          <span>{rows.length} records</span>
          <button
            className="button ghost"
            onClick={() => download(rows, columns, name)}
          >
            <Download size={15} /> Export CSV
          </button>
        </div>
      )}
    </>
  );
}
const menus = [
  {
    label: "Workspace",
    pages: [
      ["Overview", LayoutDashboard],
      ["Product catalogue", ShoppingBag],
      ["Store ASP", ChartNoAxesColumnIncreasing],
    ],
  },
  {
    label: "Predictions",
    pages: [
      ["Design-wise", Layers],
      ["Item-wise", Barcode],
      ["Store-wise", Store],
    ],
  },
  {
    label: "Planning",
    pages: [
      ["IST recommendations", ArrowLeftRight],
      ["Demand forecasting", TrendingUp],
    ],
  },
  {
    label: "Campaign planning",
    pages: [
      ["Campaigns", CalendarDays],
      ["Year-End Sale", CalendarRange],
    ],
  },
];
const slugs: Record<string, string> = {
  Overview: "overview",
  "Performance rankings":"rankings",
  "Product catalogue": "catalogue",
  "Store ASP": "asp",
  "Design-wise": "designs",
  "Item-wise": "items",
  "Store-wise": "stores",
  "IST recommendations": "ist",
  "Demand forecasting": "demand",
  Campaigns: "campaigns",
  "Year-End Sale": "year-end",
  "Admin panel": "admin",
};
const remote = [
  "https://lh3.googleusercontent.com/aida/ALJJyrBRJj9Kf8LHPAL3nf_hNra_ckbhsBil0NztIJFZ2ZyTf5GhhN7DSWjIFhVzeOF93HvSCF6-4iKHUra-mgCMRMyG9L4RBjVEYfwIjeu8SGtbKaKdRb0HFnGTcVfcY-SxuufAT0aYfZ_0fwDi50YmgQMXFFn9LGZ3N3XCUucPwMTr05_VCr0ipv04VLg5q935Pyq-nlkcsjBPItkELnAHhDpCygAE3cEdZJzt4P1gn1K05Lkd81sbzEdb5dgJssGy",
  "https://lh3.googleusercontent.com/aida/ALJJyrDXeNjXfI6sSS2DNCUNF-M5O1tWwV6luEgnyr1wiXTtGtcohBkrPylSfuJhL9TXhHWRqsXVlvYosy6jVG0DIfnwOnCAxUs5SpaYGRl352oF6AOus3yX50IKX536EeLwD6sxKVTWoGRrOELb1IIOLaQ62nr0sAOchaaVyXh0YXnzifTFguY-DVn3YRyqQs-w6wUPdI77eb7d0050Xev8e9s7u2oIvziUs7_j5obhENIc5zLtZO4O6c7N4880d87b",
  "https://lh3.googleusercontent.com/aida/ALJJyrDY-wAu3pVrkaz8ejtpE3sDNJmsreqEQrYo2mWME_qgLwwi58U9t2gpIhD7DT51E5bk_9lVqyQIDHZ_QbF_kmMkstRGvEt89rcAhDkuybniE0Obiu0PJ8zyd74g4AA4v5q5mAcyfHNIuZSSR1EpGuoqbcQFOr6xHPfoxRIGjMeKb4x5l2wGTiTtq5VTy7NCseTVlowsDg7zsV1DLJTeBADaJxkA-p6_YVexWF5mMtKOYU7k_-PSS9PWZddhCLsTF8rxlA",
  "https://lh3.googleusercontent.com/aida/ALJJyrC2-1U-Hsa9bh7_e1z6Zalr0fFgzVCTJDPcxlfjQvWhXgBnnlt-S_JR2RYnLmPdJ6Vho83Uy-ar1O5RjCYEHOl9UA9jjHvHhtf1lWuBcxJRNJ6j7FwakytM0oUvBxGeYvgPenEH1hWVIidMnZp0LiHbS0hBRadG4Oc4lxhZQdgTd-DJlu512T2DoOW3pgkpMoQ_dMaY9DKyYuxJbEqgOVkekDf3D92PndRGFIvv5Ca76zH9uzIrpjVqkgpd2euVIw",
];
import {
  House,
  Footprints,
  Pin,
  Bell,
  Pause,
  Play,
  Maximize2,
  CircleHelp,
} from "lucide-react";
import "@fontsource-variable/plus-jakarta-sans";
import "@fontsource-variable/instrument-sans";
import "./new.css";
const logo = (
  <div className="word">
    <img src="/ideas-logo.png" />
    <b>
      Retail Intelligence<small>Footwear & Bags</small>
    </b>
  </div>
);
const families = ["Home", "Shoes", "Bags"];
let originView:{hash:string,target:string,y:number}|null=null;
function App() {
  const [route, setRoute] = useState(location.hash),
    [pin, setPin] = useState(false),
    [popup, setPop] = useState(""),
    [rev, R] = useState(0),
    [search, S] = useState(""),
    [signed, L] = useState(true);
  useEffect(() => {
    const h = () => {
      setRoute(location.hash);
      setPop("");
      const prior=originView;
      if(prior&&location.hash!==prior.target){
        originView=null;
        if(location.hash===prior.hash){
          requestAnimationFrame(()=>requestAnimationFrame(()=>window.scrollTo(0,prior.y)));
          return;
        }
      }
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", h);
    return () => window.removeEventListener("hashchange", h);
  }, []);
  const [, fam, slug, term] = route.split("/"),
    family = families.includes(fam) ? fam : "Home",
    home = family === "Home",
    page = Object.keys(slugs).find((x) => slugs[x] === slug) || "Overview";
  const user = useApi<Me>("/auth/me"),
    me = user.data;
  const report = useApi<Meta>(
      me?.authenticated
        ? query("/meta", { family: home ? "All" : family, rev })
        : null,
    ),
    meta = report.data;
  const go = (p: string, w = family, q = "") => {
    location.hash = "/" + w + "/" + slugs[p] + "/" + encodeURIComponent(q);
    setPop("");
    S("");
  };
  if (user.err || report.err)
    return <State busy={false} err={user.err || report.err} />;
  if (!me) return <State busy err="" />;
  if (!me.authenticated || !signed)
    return (
      <div className="signin">
        <div>
          {logo}
          <h1>
            Smarter merchandise decisions.
            <br />
            Better retail performance.
          </h1>
          <p>Footwear & Bags · Retail Intelligence</p>
        </div>
        <section>
          <img width="100" src="/ideas-logo.png" />
          <h1>Welcome back</h1>
          <p>Sign in to your retail intelligence workspace.</p>
          <button
            className="button primary full"
            onClick={() =>
              me.mode !== "live" ? L(true) : location.assign("/api/auth/login")
            }
          >
            {me.mode !== "live"
              ? "Open local preview"
              : "Sign in with Microsoft"}
          </button>
          <p>
            {me.mode !== "live"
              ? "Saved data · Microsoft sign-in disabled"
              : "Use your organizational Microsoft 365 account."}
          </p>
        </section>
      </div>
    );
  const admin = me.role === "Admin";
  return (
    <>
      <div className={home ? "mast navy" : "mast"}>
        {logo}
        {families.map((x, i) => {
          const Icon = [House, Footprints, ShoppingBag][i];
          return (
            <button
              key={x}
              className={x === family ? "selected" : ""}
              onClick={() => go("Overview", x)}
            >
              <Icon size={17} />
              {x}
            </button>
          );
        })}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (home) setPop("search");
            else go("Product catalogue", family, search);
          }}
        >
          <Search size={16} />
          <input
            aria-label="Product search"
            placeholder="Search item, design…"
            value={search}
            onChange={(e) => S(e.target.value)}
          />
        </form>
        <span className="stamp">
          {me.mode === "demo" ? "Snapshot" : "DB sales to"}{" "}
          {meta && dateText(meta.last_date)}
        </span>
        <button aria-label="Data status" onClick={() => setPop("status")}>
          <Bell size={18} />
        </button>
        <button onClick={() => setPop("account")}>
          <b>
            {me.name}
            <small>
              {me.role} · {me.mode !== "live" ? "Preview" : "M365"}
            </small>
          </b>
          <ChevronDown size={15} />
        </button>
      </div>
      {!home && (
        <nav
          onMouseLeave={(e) => {
            if (
              document.activeElement instanceof HTMLElement &&
              e.currentTarget.contains(document.activeElement) &&
              !document.activeElement.matches(":focus-visible")
            )
              document.activeElement.blur();
          }}
          className={"rail " + (pin ? "pinned" : "")}
        >
          <button onClick={() => setPin(!pin)} aria-label="Pin navigation">
            <Pin size={17} />
            {family} Workspace
          </button>
          {[
            ...menus,
            ...(admin
              ? [
                  {
                    label: "Administration",
                    pages: [["Admin panel", ShieldCheck]],
                  },
                ]
              : []),
          ].map((g) => (
            <React.Fragment key={g.label}>
              <strong>{g.label}</strong>
              {g.pages.map(([p, I]: any) => (
                <button
                  title={p}
                  key={p}
                  className={page === p ? "on" : ""}
                  onClick={() => go(p)}
                >
                  <I size={18} />
                  {p}
                  {p.endsWith("wise") ? " Performance" : ""}
                </button>
              ))}
            </React.Fragment>
          ))}
          <button title="Performance rankings" className={"rank-access"+(page==="Performance rankings"?" on":"")} onClick={()=>go("Performance rankings")}><TrendingUp size={18} />Performance rankings</button>
          <button style={{ marginTop: "auto" }} onClick={() => setPop("help")}>
            <CircleHelp size={18} />
            Help
          </button>
          <button onClick={() => setPop("account")}>
            <Settings size={18} />
            Settings & sign out
          </button>
        </nav>
      )}
      {popup && (
        <div className="veil" onClick={() => setPop("")}>
          <div onClick={(e) => e.stopPropagation()}>
            <button style={{ float: "right" }} onClick={() => setPop("")}>
              <X size={18} />
            </button>
            {popup === "search" ? (
              <>
                <h2>Search for “{search}” in</h2>
                {families.slice(1).map((x) => (
                  <button
                    key={x}
                    className="button primary"
                    onClick={() => go("Product catalogue", x, search)}
                  >
                    {x}
                  </button>
                ))}
              </>
            ) : popup === "account" ? (
              <>
                <h2>{me.name}</h2>
                {admin && (
                  <button
                    className="button primary"
                    onClick={() => go("Admin panel", home ? "Shoes" : family)}
                  >
                    Admin panel
                  </button>
                )}
                <button
                  className="button ghost"
                  onClick={async () => {
                    if (me.mode === "live")
                      await api("/auth/logout", {
                        method: "POST",
                        headers: { "X-CSRF-Token": me.csrf! },
                      });
                    setPop("");
                    L(false);
                  }}
                >
                  Sign out
                </button>
              </>
            ) : (
              <>
                <h2>
                  {popup === "help" ? "Workspace guide" : "Reporting status"}
                </h2>
                <p>
                  {meta?.source} · Inventory{" "}
                  {meta && dateText(meta.inventory_date || "")}
                </p>
                <p>
                  Choose Shoes or Bags above. Hover over the rail to browse
                  reports. Sales follow the chosen period. Stock uses the latest
                  snapshot. Campaigns use their own edition dates.
                </p>
              </>
            )}
          </div>
        </div>
      )}
      {!meta ? (
        <State busy err="" />
      ) : home ? (
        <Home go={go} meta={meta} />
      ) : (
        <div className={"desk " + (pin ? "wide" : "")} key={family}>
          {page === "Admin panel" ? (
            admin ? (
              <Admin me={me} meta={meta} done={() => R(rev + 1)} />
            ) : (
              <p>Administrator access required.</p>
            )
          ) : (
            (originView?.target===route?[originView.hash,route]:[route]).map(hash=>{
              const [,w,slug,term]=hash.split('/');
              const page=Object.keys(slugs).find(k=>slugs[k]===slug)||'Overview';
              return <div key={hash} style={{display:hash===route?'contents':'none'}}>
                <Workspace {...{page,family,meta,go,rev,term}}/>
              </div>
            })
          )}
        </div>
      )}
      <footer className={home ? "dark" : ""}>
        {logo}
        <button onClick={() => setPop("help")}>Help & support</button>
        <span>
          IDEAS · Internal use only · {meta && dateText(meta.last_date)}
        </span>
      </footer>
    </>
  );
}
function Home({ go, meta }: any) {
  const [i, I] = useState(0),
    [pause, P] = useState(false),
    [hover, H] = useState(false);
  useEffect(() => {
    if (pause || hover) return;
    const id = setInterval(() => I((x) => (x + 1) % 4), 3000);
    return () => clearInterval(id);
  }, [pause, hover]);
  const { data: d, err, busy } = useApi<Row>("/overview"),
    k = d?.kpis || {},
    f = i % 2 ? "Bags" : "Shoes";
  const row = (x: string) => d?.families.find((r: Row) => r.family === x) || {};
  return (
    <>
      <div
        className="hero"
        onMouseEnter={() => H(true)}
        onMouseLeave={() => H(false)}
      >
        <div>
          <span className="pill">
            {
              [
                "Ladies Footwear Collection",
                "Premium Handbags",
                "New Arrivals",
                "Best Performing Designs",
              ][i]
            }
          </span>
          　0{i + 1} / 04
          <h1>
            Retail Intelligence
            <br />
            Footwear & Bags
          </h1>
          <p>
            Explore product performance, inventory opportunities, and forecasted
            demand across the retail network.
          </p>
          <button
            className="button primary"
            onClick={() => go("Overview", "Shoes")}
          >
            <Footprints size={16} /> Explore Shoes
          </button>{" "}
          <button
            className="button ghost"
            onClick={() => go("Overview", "Bags")}
          >
            <ShoppingBag size={16} /> Explore Bags
          </button>
          <div className="deck">
            {[0, 1, 2, 3].map((j) => (
              <button
                key={j}
                aria-label={"Slide " + (j + 1)}
                onClick={() => I(j)}
                className={"dot " + (i === j ? "now" : "")}
              />
            ))}
            <button aria-label="Previous slide" onClick={() => I((i + 3) % 4)}>
              <ChevronLeft />
            </button>
            <button aria-label="Pause or play" onClick={() => P(!pause)}>
              {pause ? <Play /> : <Pause />}
            </button>
            <button aria-label="Next slide" onClick={() => I((i + 1) % 4)}>
              <ChevronRight />
            </button>
          </div>
        </div>
        <section>
          <img
            key={i}
            src={["/hero.jpg", "/Bags.png", "/Shoes.png", "/login.jpg"][i]}
          />
          {i > 0 && (
            <img
              key={"remote" + i}
              referrerPolicy="no-referrer"
              src={remote[i]}
              onError={(e) => (e.currentTarget.style.display = "none")}
            />
          )}
          <b>
            {
              [
                "WS26 / SS26 Footwear Edit",
                "Structured Totes & Crossbody",
                "Early-Season Velocity Tracking",
                "Top Quartile Replenishment",
              ][i]
            }
            <small>
              {num(row(f).sold)} units sold · {dateText(meta.last_date)}
            </small>
          </b>
        </section>
      </div>
      <div className="landing">
        <State busy={busy} err={err} />
        <Card
          title="Combined Network Performance"
          action={
            d && (
              <small>
                {dateText(d.start)} – {dateText(d.end)}
              </small>
            )
          }
        >
          <div className="strip">
            {[
              "Net Sales",
              "Net Units Sold",
              "Actual Sell-through",
              "Average Selling Price",
              "Closing Inventory",
              "Stock Coverage Days",
            ].map((x, j) => (
              <div key={x}>
                {x}
                <b>
                  {
                    [
                      money(k.sales_value),
                      num(k.sold),
                      pct(k.sell_through),
                      money(k.asp, 2),
                      num(k.on_hand),
                      k.sold > 0
                        ? num(
                            (k.on_hand *
                              (1 +
                                (Date.parse(d!.end) - Date.parse(d!.start)) /
                                  86400000)) /
                              k.sold,
                          )
                        : "—",
                    ][j]
                  }
                </b>
              </div>
            ))}
          </div>
        </Card>
        <p>
          {d &&
            "Network includes all records. Other / review accounts for " +
              money(
                k.sales_value -
                  (row("Shoes").sales_value || 0) -
                  (row("Bags").sales_value || 0),
                2,
              ) +
              " and " +
              num(
                k.on_hand -
                  (row("Shoes").on_hand || 0) -
                  (row("Bags").on_hand || 0),
              ) +
              " stock units outside both workspaces."}
        </p>
        <h2>Business Workspaces</h2>
        <p>
          Select a product category workspace to analyse performance, inventory
          and demand independently.
        </p>
        <div className="pair">
          {families.slice(1).map((x) => (
            <article key={x}>
              <img src={"/" + x + ".png"} />
              <div>
                <h2>{x}</h2>
                <p>
                  {x === "Shoes"
                    ? "Footwear collections and store-by-size analytics."
                    : "Handbags, totes, shoulder bags and crossbody styles."}
                </p>
                <div className="strip">
                  <div>
                    Net units<b>{num(row(x).sold)}</b>
                  </div>
                  <div>
                    Net sales<b>{money(row(x).sales_value)}</b>
                  </div>
                  <div>
                    Sell-through<b>{pct(row(x).sell_through)}</b>
                  </div>
                </div>
                <button
                  className="button primary full"
                  onClick={() => go("Overview", x)}
                >
                  View {x} Workspace <ArrowRight size={16} />
                </button>
              </div>
            </article>
          ))}
        </div>
        <h2>Recent Business Insights</h2>
        <div className="third">
          {d?.categories
            .filter((r: Row) => families.includes(r.family))
            .slice(0, 6)
            .map((r: Row, j: number) => (
              <Card
                key={j}
                title={r.subcategory}
                sub={r.family + " · " + money(r.sales_value) + " net sales"}
              >
                <p>
                  {num(r.sold)} units sold · {pct(r.sell_through)} sell-through
                </p>
                <button
                  className="link"
                  onClick={() => go("Design-wise", r.family)}
                >
                  Explore {r.family} performance →
                </button>
              </Card>
            ))}
        </div>
      </div>
    </>
  );
}
function Workspace({ page, family, meta, go, rev, term }: any) {
  const planning=['ist','demand'].includes(slugs[page]);
  const linked=new URLSearchParams(planning?term:'');
  const predictive = planning||["Design-wise","Item-wise","Store-wise"].includes(page);
  const [start, end] = predictive && meta.saved_run ? ["2026-12-01","2026-12-15"] : todayRange(meta, meta.settings.days),
    base: Filters = { family, start, end, store: "All" };
  const [f, F] = useState<Filters>({...base,...Object.fromEntries([...linked].filter(([k])=>['start','end','item','design'].includes(k)))}),
    [draft, D] = useState(f),
    [more, M] = useState(false);
  const campaigns = page === "Campaigns" || page === "Year-End Sale";
  const apply = (x: Filters) => {
    F(x);
    D(x);
  };
  return (
    <>
      {planning&&term&&<button className="button primary drill-back" onClick={()=>originView?.target===location.hash?history.back():go(linked.has('design')?'Design-wise':'Item-wise',family)}>← Back</button>}
      <small>
        Retail Intelligence / {family} / {page}
      </small>
      <div className="section-line">
        <h1>
          {page === "Overview" ? "Performance overview" : page}
          <span className="pill">{family} Workspace</span>
        </h1>
        <button
          className="button ghost"
          onClick={() =>
            document.fullscreenElement
              ? document.exitFullscreen()
              : document.documentElement.requestFullscreen()
          }
        >
          <Maximize2 size={16} /> Full screen
        </button>
      </div>
      {!campaigns && (
        <div className="filter-panel">
          <div className="controls">
            {[
              "season",
              "subcategory",
              "profile",
              "invent_color",
              ...(family === "Shoes" ? ["invent_size"] : []),
              ...(more ? ["gender", "design", "stores"] : []),
            ].map((k) => {
              const key =
                (
                  {
                    invent_size: "size",
                    invent_color: "colour",
                    stores: "store",
                  } as Row
                )[k] || k;
              return (
                <Select
                  key={k}
                  label={key === "profile" ? "Store profile" : key}
                  value={draft[key] || "All"}
                  options={[
                    "All",
                    ...meta.options[k].map((v: any) =>
                      k === "stores"
                        ? { label: v.store_name, value: v.location_id }
                        : v,
                    ),
                  ]}
                  onChange={(v: string) => D({ ...draft, [key]: v })}
                />
              );
            })}
            <button className="button primary" onClick={() => apply(draft)}>
              Apply
            </button>
            <button className="button ghost" onClick={() => {apply(base);if(planning&&term)go(page,family)}}>
              Reset
            </button>
          </div>
          <div className="controls dates">
            {["start", "end"].map((x) => (
              <input
                key={x}
                aria-label={x}
                type="date"
                min={predictive && meta.saved_run && meta.first_date>"2026-12-01"?"2026-12-01":meta.first_date}
                max={predictive && meta.saved_run && meta.last_date<"2026-12-15"?"2026-12-15":meta.last_date}
                value={draft[x]}
                onChange={(e) => D({ ...draft, [x]: e.target.value })}
              />
            ))}
            <button className="link" onClick={() => M(!more)}>
              {more ? "Fewer" : "More"} filters
            </button>
            {Object.keys(f)
              .filter(
                (k) =>
                  !["family", "start", "end"].includes(k) && f[k] !== "All",
              )
              .map((k) => (
                <button
                  key={k}
                  className="pill"
                  onClick={() => apply({ ...f, [k]: "All" })}
                >
                  {k==="item"?"Item ID · ":""}{f[k]} ×
                </button>
              ))}
            {JSON.stringify(f) !== JSON.stringify(draft) && (
              <small>Apply to update</small>
            )}
          </div>
        </div>
      )}
      {campaigns ? (
        <Campaign key={page} family={family} year={page === "Year-End Sale"} />
      ) : page === "Performance rankings" ? (
        <Rankings key={JSON.stringify(f)+rev} f={f}/>
      ) : page === "Overview" ? (
        <Overview {...{ f, meta, go, revision: rev }} />
      ) : page === "Store ASP" ? (
        <Asp {...{ f, meta, revision: rev }} />
      ) : page === "Product catalogue" ? (
        <Catalogue
          key={term}
          initial={decodeURIComponent(term || "")}
          {...{ f, meta, revision: rev }}
        />
      ) : page === "Design-wise" || page === "Item-wise" ? (
        <PredictionGallery key={page} f={f} meta={meta} by={page==="Design-wise"?"design":"item"} />
      ) : (
        planning ? <Planning selectItem={(item:string)=>apply({...f,item})} key={JSON.stringify(f)+rev} f={{...f,item:f.item==="All"?"":f.item||""}} view={slugs[page]}/> : <Report key={page+JSON.stringify(f)} f={f} view={slugs[page]} />
      )}
    </>
  );
}
const COLOUR_PALETTE: Record<string,string> = {black:'#202124',beige:'#ddc6a8',tannin:'#9b6038',brown:'#75402b',maroon:'#771f39',pink:'#e79cab',blue:'#3777ae',golden:'#cea04e',white:'#fff','d.brown':'#492920',grey:'#989ca2',fawn:'#c39a74',navy:'#192d51','d.beige':'#b19b7e','off white':'#f6f2e6',peach:'#ffbea0',green:'#2f7156',olive:'#7a824e',silver:'#bdc5ce',tan:'#ba8250',yellow:'#f6d35b',purple:'#745086',coffee:'#624233',mustard:'#cc9221',red:'#ba3442','sky blue':'#87c8e8','dark brown':'#44271e',orange:'#e97938','army green':'#505f3d',burgundy:'#65263a','mint green':'#9cd7bc','d brown':'#45251c','l.pink':'#f2c7d4',gold:'#d6ad4e','l.brown':'#b68365',teal:'#1b827a',khaki:'#b3a17d','gun metal':'#525c62',multi:'conic-gradient(#dd896f,#eac472,#579b89,#445d98,#dd896f)'};
function Swatch({colour,big=false}:any) {
  const bg=COLOUR_PALETTE[String(colour).toLowerCase()] || 'repeating-linear-gradient(45deg,#d7dee6 0 3px,#fff 3px 6px)';
  return <span title={colour} aria-label={colour} className={'merch-swatch '+(big?'large':'')} style={{background:bg}} />;
}
function ReportPhoto({src,name,kind='banner'}:any) {
  const [failed,F]=useState(false);
  useEffect(()=>F(false),[src]);
  return <div className={'report-photo '+kind}>{src&&!failed?<img src={src} alt={name} onError={()=>F(true)} loading="lazy" referrerPolicy="no-referrer"/>:<div className="image-empty"><ImageOff size={20}/><span>Photo unavailable</span></div>}</div>;
}
function Campaign({ family, year }: any) {
  const [path,P]=useState<string[]>(year?['Year-End Sale']:[]),[stores,S]=useState(false),
    [sort,T]=useState('Default'),[term,Q]=useState(''),[page,G]=useState(1),
    [edition,E]=useState(''),[horizon,H]=useState('15'),[method,M]=useState('latest'),
    [season,F]=useState('All seasons'),[store,Store]=useState('');
  const keys=['campaign','detail_subcategory','color','size'],
    level=stores||path.length>=4?'store_name':path.length?keys[path.length]:'family';
  function move(p:string[]) {P(p);S(false);Store('');Q('');G(1);T('Default');if(p[0]!==path[0])E('');}
  useEffect(()=>G(1),[sort,term,edition,horizon,method,season,stores,store]);
  const result=useApi<Row>(query('/editions',{family,level,campaign:path[0]||'',sub:path[1]||'',colour:path[2]||'',size:path[3]||'',store,edition,horizon,method,season,year:String(year)}));
  const rows:Row[]=(result.data?.rows||[]).filter((r:Row)=>String(r[level==='family'?'campaign':level]).toLowerCase().includes(term.toLowerCase()));
  const index=sort==='Highest ST'||sort==='Lowest ST'?'actual_st':sort==='Highest sales'?'actual_units':sort==='Highest forecast units'?'expected_units':'';
  if(index)rows.sort((a,b)=>a[index]==null?1:b[index]==null?-1:(sort==='Lowest ST'?a[index]-b[index]:b[index]-a[index]));
  if(level==='size'&&sort==='Default')rows.sort((a,b)=>String(a.size).localeCompare(String(b.size),undefined,{numeric:true}));
  const title=level==='family'?'All Main campaigns':level==='detail_subcategory'?'Subcategories':level==='color'?'Choose a colour':level==='size'?'Size breakdown':'Store-wise performance';
  const cols=[
    {key:level,label:level==='size'?'Size':level==='store_name'?'Store':'Product group'},
    ...(year?[{key:'older',label:'2024/25 sold',format:num},{key:'older_st',label:'2024/25 ST',format:pct}]:[]),
    {key:'actual_units',label:year?'2025/26 sold':'Actual units',format:num},
    {key:'actual_st',label:'Actual ST',format:pct},
    ...(!year?[{key:'prior_st',label:'Expected ST',format:pct}]:[]),
    {key:'expected_units',label:'Forecast units',format:num},{key:'future',label:'Forecast ST',format:pct},
    {key:'recorded_physical_stock',label:'On hand',format:num}
  ];
  return <>
    <div className="campaign-nav">
      {(stores||path.length>(year?1:0))&&<button className="button primary drill-back" onClick={()=>move(stores?path:path.slice(0,-1))}><ChevronLeft size={16}/> Back</button>}
      <button className="link" onClick={()=>move(year?['Year-End Sale']:[])}>{year?'Year-End Sale':'Campaigns'}</button>
      {path.map((v,i)=>!(year&&i===0)&&<button key={i} className="link" onClick={()=>move(path.slice(0,i+1))}>/ {v}</button>)}
      {stores&&<span>/ Stores</span>}
    </div>
    <div className="filter-panel campaign-filters"><div className="controls">
      {!year&&<Select label="Future sell-through basis" value={method} options={[{value:'latest',label:'Latest Main edition'},{value:'trained',label:'Trained model'}]} onChange={M}/>}
      {!year&&path.length>0&&<Select label="Historical edition" value={edition||result.data?.editions?.[0]?.value||''} options={result.data?.editions||[]} onChange={E}/>}
      {!year&&<Select label="Forecast horizon" value={horizon} options={['15','30']} onChange={H}/>}
      {year&&<Select label="Season" value={season} options={['All seasons','Summer','Winter','Regular']} onChange={F}/>}
      {path.length>0&&path.length<4&&<button className="button ghost" onClick={()=>{S(!stores);Q('');}}>{stores?'Product breakdown':'Store-wise'}</button>}
    </div></div>
    <div className="section-line"><h2>{title}</h2></div>
    <div className="controls"><input placeholder={'Search '+title.toLowerCase()} value={term} onChange={e=>Q(e.target.value)}/>
      <Select label="Show first" value={sort} options={['Default','Highest forecast units','Highest sales','Highest ST','Lowest ST']} onChange={T}/>
    </div>
    <p className="help">{year?'Main Year-End editions · 18-day demand based on last year’s pace, matched to current assortment. Forecast ST is the historical pace, not stock-limited ST.':'Main editions · Expected ST compares the same duration with the valid prior-year Main edition. Future ST uses '+(method==='latest'?'the latest edition’s daily rate.':'trained demand, limited by stock.')}{' '}A dash means no valid comparison.</p>
    <State busy={result.busy} err={result.err} empty={!!result.data&&!rows.length}/>
    {result.data&&(level==='size'||level==='store_name'?<>
      <Table rows={rows} columns={cols} name="campaign-breakdown"/>
      {level==='size'&&<div className="size-actions">{rows.map(r=><button className="button primary" key={r.size} onClick={()=>move([...path,r.size])}>{r.size==='None'?'No size recorded':'Size '+r.size}</button>)}</div>}
    </>:<>
      <div className="result-line"><b>{rows.length} {title.toLowerCase()}</b><span>Page {page} of {Math.max(1,Math.ceil(rows.length/8))}</span></div>
      <div className="pair campaign-grid">{rows.slice((page-1)*8,page*8).map((r,i)=>{
        const values=year?[[ '2024/25 Actual',r.older_days+' days',r.older_st,r.older],['2025/26 Actual',r.days+' days',r.actual_st,r.actual_units],['2026/27 Forecast','18 days',r.future,r.expected_units]]:[['Actual',r.days+' days',r.actual_st,r.actual_units],['Expected ST',r.days+' days',r.prior_st,null],['Future ST',r.horizon+' days',r.future,r.expected_units]];
        const key=r[level==='family'?'campaign':level];
        return <div key={String(key)+i} className="campaign-card-wrap"><article className="campaign-merch">
          {level==='detail_subcategory'&&<ReportPhoto src={r.photo} name={key+' representative product'}/>}
          <div className="campaign-merch-body">
            {level==='color'?<div className="campaign-colour"><Swatch colour={key} big/><div><small className="caps">COLOUR</small><h3>{key}</h3></div>{r.photo&&<ReportPhoto src={r.photo} name={key+' representative product'} kind="thumb"/>}</div>:<>
              <small className="caps">{level==='family'?'Last edition · '+r.start+' – '+r.end+' · '+r.days+' days':family+' · '+season}</small><h3>{key}</h3>
              {level==='detail_subcategory'&&<div className="colour-strip">{(r.colours||[]).slice(0,7).map((c:string)=><Swatch key={c} colour={c}/>)}{(r.colours||[]).length>7&&<span>+{r.colours.length-7}</span>}</div>}
            </>}
            <div className={'periods merch-periods '+(year?'year-periods':'')}>{values.map(([label,days,v,q],n)=><div key={label}><small>{label}</small><span>{days}</span><b>{pct(v)}</b><small>{!year&&n===1?(v==null?'No prior match':'Prior-year Main only'):n===2?'Expected sell-through':'Actual sell-through'}</small>{(year||n!==1)&&<><strong>{q==null?'—':num(q)}</strong><small>{n===2?'Forecast net units':'Actual net units'}</small></>}</div>)}</div>
            <div className="merch-foot">{year?<>{r.covered_sold==null?'—':num(r.covered_sold)} units covered by stock{r.actual_units!=null&&r.actual_units>0?' · '+num(r.actual_units*18/r.days)+' at full historical pace before matching the current range':''}</>:<> {r.prior_st==null?'No prior-year match':'Prior-year Main comparison'} · {r.future==null?'Insufficient stock or history':method==='latest'?'Latest edition · '+r.latest_days+' days scaled to '+r.horizon:'Trained model'}</>}</div>
          </div>
        </article><button className="button primary full" onClick={()=>move([...path,String(key)])}>View {level==='family'?'campaign':level==='detail_subcategory'?'colours':'sizes'} <ArrowRight size={15}/></button></div>;
      })}</div>
      <div className="pagination"><button className="button ghost" disabled={page<=1} onClick={()=>G(page-1)}>Previous</button><span>{page} / {Math.max(1,Math.ceil(rows.length/8))}</span><button className="button primary" disabled={page*8>=rows.length} onClick={()=>G(page+1)}>Next</button></div>
      <details className="panel"><summary>Full register & export</summary><Table rows={rows} columns={cols.map(c=>c.key==='family'?{...c,key:'campaign',label:'Campaign'}:c)} name="campaign-register"/></details>
    </>)}
  </>;
}
function planLink(f:Filters,view:string,by:string,id:string){
  const p=new URLSearchParams({[by]:id,start:f.start,end:f.end});
  const target='#/'+f.family+'/'+view+'/'+p.toString();
  originView={hash:location.hash,target,y:window.scrollY};
  location.hash=target;
}
function IstButton({f,id}:any){
  return <button className="button primary" onClick={()=>planLink(f,'ist','item',id)}>IST recommendations <ArrowLeftRight size={15}/></button>
}
const variantCols=[
  {key:'item_id',label:'Item ID'},{key:'invent_color',label:'Colour'},{key:'invent_size',label:'Size'},
  {key:'sold',label:'Sold',format:num},{key:'on_hand',label:'On hand',format:num},
  {key:'expected_units',label:'Expected units',format:num},{key:'sell_through',label:'Actual ST',format:pct},
  {key:'expected_st',label:'Expected ST',format:pct},{key:'gap',label:'Gap (pp)',format:num},
  {key:'status',label:'Status'},{key:'remaining_units',label:'Remaining forecast',format:num}
];
const colours:Row={'Above expectation':'#296a64','On expectation':'#9bc3a4','Below expectation':'#c56764','Unavailable':'#a6b1bc','Zero net sales':'#d5a34d'};
function VariantPanel({f}:any){
  const [id,pick]=useState(''),[search,setSearch]=useState(''),[sort,setSort]=useState('item_id');
  const result=useApi<Row>(query('/prediction-detail',{...f,key:f.design,by:'design'}));
  const variants:Row[]=(result.data?.variants||[]).map((r:Row)=>({...r,status:
    r.sell_through==null||r.expected_st==null?'Unavailable':r.sold===0?'Zero net sales':
    r.gap>5?'Above expectation':r.gap< -5?'Below expectation':'On expectation'}));
  const rows=variants.filter(r=>[r.item_id,r.invent_color,r.invent_size,r.status].join(' ').toLowerCase().includes(search.toLowerCase()))
    .sort((a,b)=>sort==='item_id'?String(a.item_id).localeCompare(String(b.item_id),'en',{numeric:true}):(b[sort]??-Infinity)-(a[sort]??-Infinity));
  const parts=Object.keys(colours).map(name=>({name,value:rows.filter(r=>r.status===name).length})).filter(x=>x.value);
  const selected=rows.find(r=>r.item_id===id)||rows[0];
  const item=selected?.item_id;
  const [show,toggle]=useState(false);
  const network=useApi<Row>(show&&item?query('/prediction-detail',{...f,store:'All',profile:'All',by:'item',key:item}):null);
  return <><State busy={result.busy} err={result.err}/>
    {result.data&&<><div className="variant-layout">
    <Card title="Variant performance" sub={rows.length+' variants · '+f.design}>
      <ResponsiveContainer width="100%" height={212}><PieChart><Pie data={parts} dataKey="value" innerRadius={63} outerRadius={99} startAngle={90} endAngle={-270} isAnimationActive={false} stroke="none">
        {parts.map(p=><Cell key={p.name} fill={colours[p.name]}/>)}</Pie><Tooltip/></PieChart></ResponsiveContainer>
      {parts.map(p=><div key={p.name} className="variant-key"><i style={{background:colours[p.name]}}/>{p.name}<b>{p.value} · {(100*p.value/rows.length).toFixed(1)}%</b></div>)}
    </Card>
    <Card title="Item and variant performance" sub="All matching variants before card pagination">
      <Table rows={rows} columns={variantCols} name="variants"/>
      <div className="controls"><input placeholder="Search variants" value={search} onChange={e=>setSearch(e.target.value)}/>
      <Select label="Sort variants" value={sort} options={variantCols.filter(c=>['item_id','sold','on_hand','sell_through'].includes(c.key)).map(c=>({label:c.label,value:c.key}))} onChange={setSort}/></div>
    </Card></div>
    {item&&<div className="controls"><Select label="Compare an item across stores" value={item} options={rows.map(r=>({value:r.item_id,label:[r.item_id,r.invent_color,r.invent_size].join(' · ')}))} onChange={pick}/>
    <button className="button ghost" onClick={()=>toggle(!show)}>{show?'Hide comparison':'Compare stores'}</button></div>}
    {item&&show&&<Card title={'Cross-store performance · '+item}><State busy={network.busy} err={network.err}/>{network.data&&<Table name="store-comparison" rows={network.data.stores} columns={storeCols}/>}</Card>}</>}
  </>
}
const storeCols=[{key:'location_id',label:'Store ID'},{key:'store_name',label:'Store'},...variantCols.slice(3).filter(c=>c.key!=='status')];
function StockDecision({group}:{group:Row[]}){
  const a=group[0], shown=group.reduce((s,r)=>s+r.units,0)
  const units=(n:number)=>n+' unit'+(n===1?'':'s')
  const value=(n:any)=>n==null?'—':num(n)
  function line(r:Row,i:number){
    const send=i===0,k=send?'from':'to',v=(key:string)=>r[k+'_'+key]
    const other=send?r.total_out-shown:r.total_in-r.units
    return <tr key={send?'source':r.receiver_id}>
      <td><small>{send?'SEND FROM':'RECEIVE AT'}</small><strong>{send?r.source:r.destination}</strong>
      {other>0&&<small>{other} units {send?'sent on other routes':'from other senders'}</small>}</td>
      <td><b>{v('sold')} net sold</b><small>{pct(v('actual_st'))} ST</small></td>
      <td>{value(v('30d'))} / {value(v('60d'))}</td>
      <td>{v('last_sale')?dateText(v('last_sale')):'None in period'}<small>{v('stock_days')==null?'Daily stock unavailable':v('stock_days')+' of '+r.period_days+' days in stock'}</small></td>
      <td>{send?'Keep ≥ '+r.reserve:'Target '+r.target}<small>{send?(r.from_stock-r.reserve)+' spare':(r.target-r.to_stock)+' short'}</small></td>
      <td><b>{send?'−'+shown:'+'+r.units}</b></td>
      <td><b>{v('stock')} → {send?r.sender_final:r.receiver_final}</b><small>{send?'After all sends':'After all receipts'}</small></td>
      <td>{v('cover')==null?'No sales rate':v('cover')+' → '+v('final_cover')}</td>
      {a.period_end==='2026-12-15'&&<td>{value(v('forecast'))}</td>}
    </tr>
  }
  return <article className="ist-route stock-plan">
    <div className="ist-title"><ReportPhoto src={a.image} name={a.design} kind="table-thumb"/>
      <div><strong>{a.design}</strong><small>Item {a.item_id} · {a.colour}{a.size&&!['None','Unmapped'].includes(a.size)?' · Size '+a.size:''}</small></div>
      <b>Draft · {units(shown)} to {group.length} {group.length===1?'store':'stores'}</b>
    </div>
    <div className="plan-scroll"><table><thead><tr>{['Store',a.period_days+'D sales','30D / 60D sold','Last net sale','Stock rule','Move','Stock · full plan','Cover · days',...(a.period_end==='2026-12-15'?['16–31 Dec forecast']:[])].map(h=><th key={h}>{h}</th>)}</tr></thead>
      <tbody>{[a,...group].map(line)}</tbody></table></div>
    <div className="plan-read"><strong>{dateText(a.period_start)} – {dateText(a.period_end)}</strong> · {a.total_out} of {a.from_stock} units leave {a.source} in the full draft. {a.sender_final} remain against a minimum of {a.reserve}.</div>
    {group.map(r=><div className="plan-read" key={r.receiver_id}>
      <b className={r.decision.startsWith('Review')?'warn':''}>{r.decision}</b> {r.destination} · {r.to_stock===0?'No stock left. ':''}
      {r.to_sold===1?'Only one net unit sold. Check recent demand before sending. ':''}
      {r.receiver_final<r.target?(r.target-r.receiver_final)+' units still needed after all receipts. ':'Target met after all receipts. '}
      {r.from_forecast>r.sender_final&&'The sender’s forecast exceeds its remaining stock. '}
      {r.to_forecast!=null&&r.to_forecast<=r.to_stock&&'Existing stock covers the saved forecast. Review before sending.'}
    </div>)}
    <details className="ist-explain"><summary>Why this quantity?</summary>
    Targets use 125% of net sales rounded up. Transfers only go to stores with less stock and higher sell-through. Cover uses stock divided by average daily net sales in this period. A dash means unavailable. Check current stock and pending shipments before dispatch.
    </details>
  </article>
}

function TransferReview({data,err,busy,labels,f,selectItem}:any){
  const [q,search]=useState(''),[filter,choose]=useState('All routes'),[limit,more]=useState(12);
  const [table,toggle]=useState(false);
  if(!data)return <State err={err} busy={busy}/>;
  const all:Row[]=data.rows;
  const rows=all.filter(r=>[r.design,r.item_id,r.colour,r.size,r.source,r.destination].join(' ').toLowerCase().includes(q.trim().toLowerCase())
    &&(filter==='All routes'||(filter==='Out of stock'?r.to_stock===0:r.review===filter||r.decision===filter)));
  const cols=Object.keys(all[0]||{}).filter(k=>k!=='image').map(key=>({key,label:labels[key]||key.replaceAll('_',' '),format:key.endsWith('_st')?pct:undefined}));
  const groups=new Map<string,Row[]>()
  for(const r of rows){const id=r.item_id+'|'+r.sender_id;if(!groups.has(id))groups.set(id,[]);groups.get(id)!.push(r)}
  const a=data.audit;
  const evidence:Row[]=data.evidence||[];
  const noSales=evidence.some(r=>r.net_sold!=null)&&!evidence.some(r=>r.net_sold>0);
  const reason=noSales?'No store shows positive net sales for this item in the checked data. There is no demand-based destination.':!data.branches?'No matching retail stores.':!a.checked?'No valid stock records for this selection.':!a.donors?'No store has units above its reserve.':!a.receivers?'No store with recorded demand is below its target.':'No matching route meets the stock, sell-through and store filters.';
  return <Card title="Recommended stock transfers" sub={data.source}>
    {!!data.related?.length&&<div className="controls"><Select label="Item in this design" options={data.related.map((r:Row)=>({value:r.item_id,label:[r.item_id,r.invent_color,r.invent_size].join(' · ')}))} value={f.item} onChange={selectItem}/></div>}
    <div className="controls">
      <input placeholder="Search item, design or store" value={q} onChange={e=>{search(e.target.value);more(12)}}/>
      <Select label="Show" options={['All routes','Review low volume','Review sender forecast','Replenishment','Sender has sales','Zero net sales at sender','Out of stock']} value={filter} onChange={(v:string)=>{choose(v);more(12)}}/>
      <button className="button ghost" onClick={()=>toggle(!table)}>{table?'Show cards':'Full table'}</button>
      <button className="button primary" disabled={!rows.length} onClick={()=>download(rows,cols,'IST-draft')}>Export {rows.length} routes</button>
    </div>
    {all.length>0&&<div className="plan-totals ist-summary">{[['Routes',rows.length],['Draft units',rows.reduce((s,r)=>s+r.units,0)],['Receiving stores',new Set(rows.map(r=>r.destination)).size],['Sending stores',new Set(rows.map(r=>r.source)).size]].map(([name,n])=><div key={name}><small>{name}</small><h2>{num(n)}</h2></div>)}</div>}
    <p className="help">{data.branches} stores · {a.checked} store/item records checked · {a.excluded} excluded · Draft only. No stock has moved.</p>
    <p className="help">{data.note} Move shows the filtered draft. Stock and cover include all proposed routes, even those hidden by filters. Sales windows overlap.</p>
    {!!evidence.length&&<details className="ist-explain" open={!all.length}><summary>Store check · Item {f.item} · {evidence.length} stores</summary>
      {!all.length&&<p><b>{reason}</b> Try another variant above to check its own sales and stock.</p>}
      <Table rows={evidence} name={'IST-check-'+f.item} columns={[
        {key:'store_name',label:'Store'},{key:'location_id',label:'ID'},{key:'net_sold',label:'Net sold',format:num},
        {key:'on_hand',label:'On hand',format:num},{key:'st',label:'Actual ST',format:pct},{key:'target',label:'Target units',format:num},{key:'reason',label:'Assessment'}]}/>
    </details>}
    <details className="ist-explain"><summary>How quantities and sell-through are calculated</summary>
      Sell-through uses net units sold divided by sold plus original stock. The draft targets 125% of period sales, rounded up. Each sender keeps at least one unit or its target, whichever is greater. Stock before and after each move includes earlier draft allocations. A complete export can have no transaction for a stocked item. That counts as zero sales. Unconfirmed sales and missing stock are excluded. Store filters apply after network allocation.
    </details>
    {!rows.length&&evidence.length&&!all.length?null:!rows.length?<p className="empty">{all.length?'No results for this search or view.':reason+' '+a.donors+' potential senders · '+a.receivers+' stores below target.'}</p>:table?
      <Table name="IST" rows={rows.slice(0,limit)} columns={cols} exportable={false}/>:
      <div className="decision-list">{Array.from(groups.entries()).slice(0,limit).map(([key,group])=><StockDecision key={key} group={group}/>)}</div>}
    {(table?rows.length:groups.size)>limit&&<button className="button ghost" onClick={()=>more(limit+12)}>Show more</button>}
  </Card>
}

function Planning({f,view,selectItem}:any){
  const ist=view==='ist';
  const [grain,setGrain]=useState(f.design&&f.design!=='All'?'design':'item');
  const [h,setH]=useState(f.end==='2026-12-15'?'16':'15');
  const [q,setQ]=useState(''),[limit,more]=useState(100);
  const {data,busy,err}=useApi<Row>(query('/planning',{...f,view,grain,horizon:h}));
  const rows:Row[]=(data?.rows||[]).filter((r:Row)=>Object.entries(r).some(([k,v])=>k!=='image'&&String(v??'').toLowerCase().includes(q.trim().toLowerCase())));
  const labels:Row={item_id:'Item ID',invent_size:'Size',invent_color:'Colour',store_name:'Store',location_id:'Store ID',known_stock:'On hand',l60d_net_units:'L60D sales',l30d_net_units:'L30D sales',l15d_net_units:'L15D sales',avg_sale_daily:'Avg sale / day',sales_basis:'Sales basis',rounded_avg_sale:'Rounded avg sale',stock_days_display:'Cover (days)',gross_demand:h+'D demand',stock_required:'Refill units',business_status:'Status',source:'From store',destination:'To store',from_actual_st:'From ST',to_actual_st:'To ST',from_before:'Source stock',from_after:'Source after',to_before:'Destination stock',to_after:'Destination after'};
  if(ist)return <TransferReview {...{data,err,busy,labels,f,selectItem}}/>;
  const keys=Object.keys(data?.rows[0]||{});
  if(keys.includes('image')){keys.splice(keys.indexOf('image'),1);keys.splice(1,0,'image')}
  const cols=keys.map(key=>({key,label:labels[key]||key[0].toUpperCase()+key.slice(1),format:key.endsWith('_st')?pct:typeof rows.find(r=>r[key]!=null)?.[key]==='number'?num:undefined}));
  function total(key:string){return rows.some(r=>r[key]!=null)?num(rows.reduce((a,r)=>a+(r[key]??0),0)):'—'}
  return <Card title={ist?'Recommended stock transfers':'Demand planning register'} sub={data?.source}>
    <div className="controls">
      {!ist&&<><Select label="Plan by" value={grain} options={['item','design','store','detail'].map(value=>({value,label:value==='detail'?'Item by store':value+'-wise'}))} onChange={setGrain}/>
      <Select label="Demand period" value={h} options={['7','15','16','30'].map(value=>({value,label:value==='16'&&f.end==='2026-12-15'?'Remaining December (16 days)':value+' days'}))} onChange={setH}/></>}
      <input placeholder="Search records" value={q} onChange={e=>setQ(e.target.value)}/>
      <button className="button ghost" disabled={!rows.length} onClick={()=>download(rows,cols,view)}>Export {rows.length} rows</button>
    </div>
    <State busy={busy} err={err}/>
    {data&&<>
      <p className="help">{data.branches} retail stores · {ist?'Same SKU only. Lower sell-through to higher sell-through. Target stock is 125% of period sales, rounded up. Source keeps the larger of one unit or its target. Store filters apply after allocation. Draft only.':'Demand uses the first complete positive 15, 30 or 60-day sales rate through the end date. Partial stock values are provisional.'}</p>
      {rows.length?<><div className="plan-totals">{(ist?[['Routes',num(rows.length)],['Suggested units',total('units')]]:[['On hand (known)',total('known_stock')],[h+'-day demand (known)',total('gross_demand')]]).map(([label,v])=><div key={label}><small>{label}</small><h2>{v}</h2></div>)}</div>
      <Table rows={rows.slice(0,limit)} columns={cols} name={view} exportable={false}/>
      {limit<rows.length&&<button className="button ghost" onClick={()=>more(limit+100)}>Show more</button>}</>:<p className="empty">{ist&&!q?'No eligible transfer. Check stock availability and sales dates, or clear filters to see other items.':'No matching records'}</p>}
    </>}
  </Card>
}

function PredictionGallery({f,by,explore,compare}:any) {
  const [term,Q]=useState(''),[search,S]=useState(''),[mode,M]=useState('actual'),[pace,setPace]=useState('All movers'),[status,U]=useState('All products'),[sort,T]=useState('sold'),[limit,L]=useState('6'),[page,P]=useState(1),[detail,D]=useState<Row|null>(null),[table,V]=useState(false);
  useEffect(()=>{const t=setTimeout(()=>Q(search),250);return()=>clearTimeout(t)},[search]);
  useEffect(()=>{P(1);D(null)},[JSON.stringify(f),term,mode,status,pace,sort,limit,by]);
  const result=useApi<Row>(query('/prediction-cards',{...f,by,search:term,mode,status,pace,sort,limit:Number(limit),page}));
  const rows:Row[]=result.data?.rows||[],total=result.data?.total||0;
  const forecast=result.data?.forecast_available===true;
  const stats=(label:string,v:any,units=false)=><div className="prediction-stat"><small>{label}</small><b>{units?num(v):pct(v)}</b></div>;
  const bar=(label:string,v:any,kind:string)=><div className="prediction-bar"><div><span>{label}</span><b>{pct(v)}</b></div><div className={'prediction-track '+(v==null?'missing':'')}><i className={kind} style={{width:Math.min(100,Math.max(0,(v||0)*100))+'%'}}/></div></div>;
  const cols=[{key:'design',label:'Design'},...(by==='item'?[{key:'item_id',label:'Item ID'},{key:'colour',label:'Colour'},{key:'size',label:'Size'}]:[]),{key:'sold',label:'Net units sold',format:num},{key:'on_hand',label:'On hand',format:num},{key:'receiving',label:'Supply base',format:num},{key:'expected_st',label:'Expected ST',format:pct},{key:'sell_through',label:'Actual ST',format:pct},{key:'remaining_units',label:'Remaining forecast',format:num}];
  return <>
    <div className="filter-panel prediction-filter"><div className="section-line"><h2>{by==='design'?'Design':'Item'}-wise predictive sell-through</h2><div className="segmented"><button className={mode==='actual'?'chosen':''} onClick={()=>{M('actual');T('sold')}}>Actual vs Expected</button><button className={mode==='remaining'?'chosen':''} onClick={()=>{M('remaining');T('remaining');U('All products')}}>Remaining December</button></div></div>
      <p className="help">{forecast?'Saved report · 1–15 Dec 2026 actual vs expected · 16–31 Dec forecast · '+result.data?.source_run+'': 'Recorded sales and closing inventory · Expected and remaining forecast require your saved V94 December run and the 1–15 December 2026 period.'}</p>
      {mode==='actual'&&<div className="performance-options"><span>Performance</span>{['All products','Above expectation','On expectation','Below expectation','No net sales','Data review'].map(v=><label key={v}><input type="radio" checked={status===v} onChange={()=>U(v)}/>{v}</label>)}</div>}
    </div>
    {compare&&mode==='actual'&&<VariantPanel key={JSON.stringify(f)} f={f}/>}
    <div className="section-line"><h2>{by==='design'?'Design':'Item'} catalogue</h2><div className="segmented"><button className={!table?'chosen':''} onClick={()=>V(false)} aria-label="Card view"><Grid2X2 size={16}/></button><button className={table?'chosen':''} onClick={()=>V(true)} aria-label="Table view"><List size={16}/></button></div></div>
    <div className="controls"><input placeholder="Search item, design or product…" value={search} onChange={e=>S(e.target.value)}/>
      {!compare&&!explore&&<Select label="Sales pace" value={pace} options={['All movers','Fast movers','Slow movers','Steady movers']} onChange={setPace}/>}
      <Select label="Show first" value={sort} options={[{value:'sold',label:'Highest recorded sales'},{value:'expected',label:'Highest expected sales'},{value:'gap',label:'Largest below-expectation gap'},{value:'remaining',label:'Highest remaining forecast'},{value:'sell_through',label:'Highest actual ST'}]} onChange={T}/>
      <Select label="Cards per page" options={['6','12','24']} value={limit} onChange={L}/>
    </div>
    {!compare&&!explore&&<p className="help">Sales pace uses actual units before search. Fast movers are in the top quarter of positive sellers. Slow movers have stock left and fall in the bottom quarter or recorded zero net sales. Ties stay together.</p>}
    <State busy={result.busy} err={result.err} empty={!!result.data&&!total}/>
    {result.data&&<>
      <div className="result-line"><b>Showing {total===0?0:(page-1)*Number(limit)+1}–{Math.min(total,page*Number(limit))} of {num(total)} products</b><span>{forecast?'Frozen V94 forecast':'Actuals only'}</span></div>
      {table?<Table rows={rows} columns={cols} name="predictive-report" actions={(r:Row)=><div style={{display:'flex',gap:8}}>
        <button className="button ghost" onClick={()=>explore?explore(r):D(r)}>{explore?'Explore items':'View details'}</button>
        {by==='item'&&<IstButton f={f} id={r.item_id}/>}</div>}/>:<div className="pair prediction-grid product-list">{rows.map(r=><article className="prediction-card" key={r.key}>
        <div className="prediction-head"><Gallery images={r.images} name={r.name}/><div className="prediction-identity"><h3>{r.name}</h3><p>Design: {r.design}</p>{by==='item'&&<><strong>Item ID: {r.item_id}</strong><p>{r.colour} · {r.size==='None'?'No size':r.size}</p></>}<p>{r.retail_price==null?'Retail price unavailable':money(r.retail_price)}</p><span className={'prediction-status '+(r.status==='Above expectation'?'positive':r.status==='Below expectation'?'negative':'')}>{r.status||'Data review'}</span></div></div>
        {mode==='actual'?<><div className="prediction-three">{stats('Recorded units',r.sold,true)}{stats('On hand',r.on_hand,true)}{stats('Supply base',r.receiving,true)}</div>
        <div className="prediction-two">{stats('Expected ST · known',r.expected_st)}{stats('Actual ST',r.sell_through)}</div>{bar('Expected',r.expected_st,'expected')}{bar('Actual',r.sell_through,'actual')}<div className="prediction-two prediction-bottom"><div><small>Performance gap</small><b>{r.gap==null?'—':(r.gap>0?'+':'')+Number(r.gap).toFixed(2)+' pp'}</b></div><div><small>Sales shortfall</small><b>{r.expected_units==null?'—':num(Math.max(0,r.expected_units-r.sold))}</b></div></div>
        <p className="help">{forecast?num(r.forecast_pairs)+' / '+num(r.recorded_pairs)+' pairs with forecasts'+(r.forecast_pairs<r.recorded_pairs?' · Partial coverage':''):'No matching saved forecast · actual recorded performance is still available.'}</p></>:<div className="prediction-hero"><small>Expected sell-through</small><b>{pct(r.remaining_st)}</b><span>16–31 December 2026</span><p>{r.remaining_units==null?'Forecast unavailable':num(r.remaining_units)+' forecast units · '+num(r.future_pairs)+' matched pairs'}</p></div>}
        <div className="card-detail-action">
        <button className="button primary full" onClick={()=>explore?explore(r):D(r)}>{explore?"Explore items":compare?"Compare across stores":"View details"} <ArrowRight size={16}/></button></div>
      </article>)}</div>}
      <div className="pagination"><button className="button ghost" disabled={page<=1} onClick={()=>P(page-1)}>Previous</button><span>{page} / {Math.max(1,Math.ceil(total/Number(limit)))}</span><button className="button primary" disabled={page*Number(limit)>=total} onClick={()=>P(page+1)}>Next</button></div>
    </>}
    {detail&&<ProductDetail row={detail} f={compare?{...f,store:"All",profile:"All"}:f} by={by} prediction close={()=>D(null)}/>}
  </>;
}
function Report({ f, view }: any) {
  const [h, H] = useState("15"),
    [q, Q] = useState(""),
    [limit, L] = useState(view==="stores"?12:100);
  const { data, err, busy } = useApi<Row[]>(
    query("/analysis", { ...f, view, horizon: h }),
  );
  const [branch,setBranch]=useState<Row|null>(null),[design,setDesign]=useState<Row|null>(null),[offset,setOffset]=useState(0);
  const plan = ["demand", "ist"].includes(view);
  const rows = (data || []).filter((r) =>
    Object.values(r).some((v) =>
      String(v).toLowerCase().includes(q.toLowerCase()),
    ),
  );
  const rawColumns = Object.keys(data?.[0] || {});
  if(view==="demand"&&rawColumns.includes("image")){rawColumns.splice(rawColumns.indexOf("image"),1);rawColumns.splice(rawColumns.indexOf("item_id")+1,0,"image");}
  const cols = rawColumns
    .filter(
      (k) =>
        ![
          "available_onhand",
          "negative_sales",
          "missing_stock",
          "negative_stock",
        ].includes(k),
    )
    .map((key) => ({
      key,
      label:
        (
          {
            sell_through: "Actual ST", expected_st:"Expected ST",gap:view==="demand"?"Stock needed (units)":"Gap (pp)",daily:"Avg units/day",on_hand:"On hand",demand:"Demand (units)",status:"Stock status",
            sales_value: "Net sales (PKR)",
            asp: "ASP (PKR)",
            basis: "Basis (days)",
            cover: "Cover (days)",
            coverage_issue: "Review stock",
          } as Row
        )[key] || key.replaceAll("_", " "),
      format:
        ["sell_through","expected_st","from_actual_st","to_actual_st","from_expected_st","to_expected_st"].includes(key)
          ? pct
          : key === "coverage_issue"
            ? (x: boolean) => (x ? "Review" : "—")
            : ["sales_value", "asp"].includes(key)
              ? (x: any) => money(x, 2)
              : typeof data?.find((r) => r[key] != null)?.[key] === "number"
                ? (x: any) =>
                    x == null
                      ? "—"
                      : Number(x.toFixed(3)).toLocaleString("en-US")
                : undefined,
    }));
  if(branch) return <>
    <div className="section-line"><button className="button primary drill-back" onClick={()=>{if(design)setDesign(null);else setBranch(null);window.scrollTo(0,0)}}>← Back to {design?"designs":"all stores"}</button>
    <h2>{branch.store_name} · {branch.location_id}{design?" / "+design.design:""}</h2></div>
    <div hidden={!!design}><PredictionGallery by="design" f={{...f,store:branch.location_id}} explore={(r:Row)=>{setDesign(r);window.scrollTo(0,0)}}/></div>
    {design&&<PredictionGallery by="item" f={{...f,store:branch.location_id,design:design.design}} compare/>}
  </>;
  return (
    <Card
      title={
        view === "ist"
          ? "Potential transfers"
          : view === "demand"
            ? "Item and store demand"
            : "Recorded performance"
      }
      sub={
        plan
          ? view==="demand" ? "In-stock items first · Ranked by last 15 days’ sales within each group · Sales through "+dateText(f.end)+" · Latest imported stock · Demand and refill rounded to units" : "Saved V94 December plan · Same item only · Donor demand plus 25% reserve · Filters apply after allocation. No stock is moved."
          : data?.[0]?.source_run ? "1–15 Dec 2026 · Actual vs expected · Saved run "+data[0].source_run : busy ? "Loading performance…" : "Recorded sales · Expected ST requires a matching saved run for 1–15 Dec 2026."
      }
    >
      <div className="controls">
        <input
          placeholder="Search records"
          value={q}
          onChange={(e) => {Q(e.target.value);setOffset(0)}}
        />
        {view==="demand" && (
          <Select
            label="Horizon (days)"
            options={["7", "15", "30"]}
            value={h}
            onChange={H}
          />
        )}
        <button
          className="button ghost"
          disabled={!rows.length}
          onClick={() => download(rows, cols, view)}
        >
          Export {rows.length} rows
        </button>
      </div>
      <State {...{ err, busy }} />
      {data && view==="stores" && <div className="pair prediction-grid store-list">{rows.slice(offset,offset+6).map(r=><article className="prediction-card" key={r.location_id}><div className="prediction-head"><div className="store-card-icon"><ShoppingBag size={30}/></div><div><small>{r.location_id} · {r.profile}</small><h3>{r.store_name}</h3></div></div><div className="prediction-three">{[['Net units sold',r.sold],['On hand',r.on_hand],['Supply base',r.receiving]].map(([label,v])=><div key={label}><small>{label}</small><h3>{num(v)}</h3></div>)}</div><div className="prediction-two"><div><small>Actual ST</small><h2>{pct(r.sell_through)}</h2></div><div><small>Expected ST · known</small><h2>{pct(r.expected_st)}</h2></div></div><div className="prediction-track"><i className="actual" style={{width:Math.min(100,Math.max(0,(r.sell_through||0)*100))+'%'}}/></div>{r.source_run?<><div className={'prediction-track '+(r.expected_st==null?'missing':'')}><i className="expected" style={{width:Math.min(100,Math.max(0,(r.expected_st||0)*100))+'%'}}/></div><p className="help">{r.gap==null?'No comparable forecast':'Gap '+Number(r.gap).toFixed(2)+' pp'} · {r.forecast_pairs}/{r.recorded_pairs} pairs forecast</p></>:<p className="help">Net sales {money(r.sales_value)} · ASP {money(r.asp,2)}</p>}<button className="button primary full" onClick={()=>{setBranch(r);window.scrollTo(0,0)}}>Explore designs <ArrowRight size={16}/></button></article>)}</div>}
      {view==="stores"&&data&&<><State busy={false} err="" empty={!rows.length}/>{rows.length>6&&<div className="pagination"><button className="button ghost" disabled={!offset} onClick={()=>setOffset(offset-6)}>Previous</button><span>Page {1+offset/6} / {Math.ceil(rows.length/6)}</span><button className="button primary" disabled={offset+6>=rows.length} onClick={()=>setOffset(offset+6)}>Next</button></div>}</>}
      {data && <details open={view!=="stores"}><summary>Full register</summary><Table rows={view==="stores"?rows:rows.slice(0, limit)} columns={cols} exportable={false}/></details>}
      {view!=="stores" && limit < rows.length && (
        <button className="button primary" onClick={() => L(limit + (view==="stores"?12:100))}>
          Show more
        </button>
      )}
    </Card>
  );
}
function Rankings({f}:any){
 const shoes=f.family==='Shoes';
 const names:Record<string,string>={design:'Designs',store:'Stores',subcategory:'Subcategories',colour:'Colours',...(shoes?{size:'Sizes'}:{}),item:'Items'};
 const metrics:Record<string,string>={sold:'Net units sold',sales_value:'Net sales (PKR)',st:'Sell-through',asp:'Average selling price',on_hand:'On hand'};
 const options=(o:Record<string,string>)=>Object.entries(o).map(([value,label])=>({value,label}));
 const [path,setPath]=useState<Row[]>([]),[group,G]=useState('design'),[metric,M]=useState('sold'),[order,O]=useState('Top'),[count,C]=useState('10'),[stock,S]=useState('All'),[minimum,N]=useState('0'),[term,T]=useState(''),[page,P]=useState(0);
 const filters=Object.fromEntries(path.map(x=>[x.key,x.id]));
 const groups=Object.keys(names).filter(k=>!(k in filters)&&!(filters.item&&k!=='store'));
 const result=useApi<Row[]>(query('/rankings',{...f,...filters,group}));
 const rows=result.data||[];
 const lowest=order==='Bottom';
 const candidates=rows.filter(r=>{
   if(r[metric]==null && !(stock==='Stock with no net sales'&&metric==='sold'&&r.sold==null))return false;
   if(metric==='st'&&(r.performance==='Review data'||(+minimum===0&&r.performance==='Low volume')))return false;
   if(+minimum>0&&(r.supply==null||r.supply<+minimum))return false;
   if(stock!=='All'&&(r.invalid||(stock==='In stock'?!(r.on_hand>0):stock==='Sold out'?!(r.on_hand===0&&r.sold>0):!(r.on_hand>0&&(r.sold===0||r.sold==null)))))return false;
   return [r.label,r.id,r.colour,r.size].join(' ').toLowerCase().includes(term.trim().toLowerCase());
 }).sort((a,b)=>(lowest?1:-1)*(a[metric]-b[metric])||String(a.label).localeCompare(String(b.label))||String(a.id).localeCompare(String(b.id)));
 const ranked=candidates.slice(0,count==='All'?undefined:+count).map((r,i):Row=>({...r,rank:i+1}));
 const current=Math.min(page,Math.max(0,Math.ceil(ranked.length/20)-1));
 function open(r:Row,next:string){
   setPath([...path,{key:group,id:r.id,text:group==='store'?r.label:r.id,term,page:current,stock,minimum,metric,order,count}]);
   G(next);P(0);T('');S('All');N('0');C('All');
 }
 function back(i:number){
   const p=path[i];setPath(path.slice(0,i));G(p.key);T(p.term);P(p.page);S(p.stock);N(p.minimum);M(p.metric);O(p.order);C(p.count)
 }
 const next=groups.filter(k=>k!==group&&(group!=='item'||k==='store')).sort((a,b)=>['size','colour','design','store','item','subcategory'].indexOf(a)-['size','colour','design','store','item','subcategory'].indexOf(b));
 const exportCols=['rank','id','label',...(group==='item'?['colour',...(shoes?['size']:[])]:[]),'sold','sales_value','on_hand','st','asp','invalid','missing_stock','negative_stock','performance'].map(key=>({key,label:key==='st'?'Sell-through (%)':key==='invalid'?'Unverified stock rows':metrics[key]||key}));
 return <Card title={order+' '+(count==='All'?'':count+' ')+names[group].toLowerCase()+' by '+metrics[metric].toLowerCase()} sub={dateText(f.start)+' – '+dateText(f.end)+' · Net sales after returns · Latest imported stock'} action={<button className="button ghost" disabled={!ranked.length} onClick={()=>download(ranked.map(r=>({...r,st:r.st==null?null:r.st*100})),exportCols,group+'-'+order+'-'+metric)}>Export {ranked.length} rows</button>}>
 {!!path.length&&<div className="controls"><button className="button primary drill-back" onClick={()=>back(path.length-1)}>← Back</button>{path.map((p,i)=><button key={i} className="link" onClick={()=>back(i)}>{names[p.key]} / {p.text} ×</button>)}</div>}
 <div className="controls">
 <Select label="Compare" value={group} options={options(Object.fromEntries(groups.map(k=>[k,names[k]])))} onChange={(v:string)=>{G(v);T('');P(0)}}/>
 <Select label="Rank by" value={metric} options={options(metrics)} onChange={(v:string)=>{M(v);P(0)}}/>
 <Select label="Order" value={order} options={['Top','Bottom']} onChange={(v:string)=>{O(v);P(0)}}/>
 <Select label="Show" value={count} options={['5','10','20','30','All']} onChange={(v:string)=>{C(v);P(0)}}/>
 <Select label="Stock" value={stock} options={['All','In stock','Sold out','Stock with no net sales']} onChange={(v:string)=>{S(v);P(0)}}/>
 <Select label="Minimum supply" value={minimum} options={[{value:'0',label:metric==='st'?'10 (default)':'0'},'1','5','10','25','50','100']} onChange={(v:string)=>{N(v);P(0)}}/>
 </div>
 <div className="controls"><input aria-label="Search rankings" placeholder={'Search '+names[group].toLowerCase()+' or ID'} value={term} onChange={e=>{T(e.target.value);P(0)}}/><button className="link" onClick={()=>{setPath([]);G('design');M('sold');O('Top');C('10');S('All');N('0');T('');P(0)}}>Reset rankings</button></div>
 <p className="help">{ranked.length} of {candidates.length} eligible · {rows.filter(r=>r.invalid>0).length} groups with stock exceptions. Flagged ratios use recorded stock only and are excluded from sell-through rankings. Missing sales stay blank. {metric==='st'&&'Minimum supply defaults to 10. Choose 1 to include low volume.'}</p>
 <State busy={result.busy} err={result.err} empty={!!result.data&&!ranked.length}/>
 {!!ranked.length&&<div className="table-scroll"><table className="rank8"><thead><tr><th>Rank</th><th>{names[group]}</th>{Object.entries(metrics).map(([k,v])=><th key={k} className="right"><button onClick={()=>{if(k===metric)O(lowest?'Top':'Bottom');else M(k);P(0)}}>{v}{k===metric?(lowest?' ↑':' ↓'):''}</button></th>)}{!!next.length&&<th>Break down by</th>}</tr></thead>
 <tbody>{ranked.slice(current*20,current*20+20).map(r=><tr key={r.id}><td>{r.rank}</td><td><div className="rank-name">{r.image&&<ReportPhoto src={r.image} name={r.label} kind="table-thumb"/>}<div><b>{r.label}</b><small>{[r.label!==r.id?r.id:null,r.colour,shoes?r.size:null,r.invalid?[r.missing_stock?r.missing_stock+' missing stock':null,r.negative_stock?r.negative_stock+' negative stock':null].filter(Boolean).join(' · '):r.performance==='Review data'?'Review data':null].filter(Boolean).join(' · ')}</small></div></div></td>
 {Object.keys(metrics).map(k=><td className={'right '+(k===metric?'highlight8':'')} key={k}>{k==='st'?pct(r.st):num(r[k])}</td>)}
 {!!next.length&&<td><select aria-label={'Explore '+r.id} value="" onChange={e=>open(r,e.target.value)}><option value="" disabled>Explore…</option>{next.map(k=><option key={k} value={k}>{names[k]}</option>)}</select></td>}</tr>)}</tbody></table></div>}
 {ranked.length>20&&<div className="pagination"><button disabled={!current} onClick={()=>P(current-1)}>Previous</button><span>{current+1} / {Math.ceil(ranked.length/20)}</span><button disabled={(current+1)*20>=ranked.length} onClick={()=>P(current+1)}>Next</button></div>}
 </Card>
}

function Overview({ f, meta, revision, go }: any) {
  const mix = useApi<Row>(query("/analysis", { ...f, view: "mix", revision })),
    m = mix.data;
  const [units, U] = useState(false);
  const products = useApi<Row>(
    query("/catalogue", { ...f, limit: 5, revision }),
  );
  const { data, err, busy } = useApi<Row>(
    query("/overview", { ...f, revision }),
  );
  if (!data) return <State busy={busy} err={err} />;
  const k = data.kpis;
  const tiles = [
    [
      "Net sales",
      money(k.sales_value),
      "Including tax · after returns",
      Wallet,
      "blue",
    ],
    [
      "Net units sold",
      num(k.sold),
      "Recorded net sales units",
      ShoppingBag,
      "teal",
    ],
    [
      "Sell-through",
      pct(k.sell_through),
      "Sold ÷ (sold + closing stock)",
      TrendingUp,
      "gold",
    ],
    [
      "On hand",
      num(k.on_hand),
      meta.inventory_date
        ? "Closing " + dateText(meta.inventory_date)
        : "Latest imported stock",
      Boxes,
      "blue",
    ],
    [
      "ASP",
      money(k.asp, 2),
      "Net sales ÷ net units",
      ChartNoAxesColumnIncreasing,
      "teal",
    ],
    [
      "Receiving",
      num(k.receiving),
      "Net units + recorded on hand",
      Package,
      "gold",
    ],
  ];
  tiles.splice(3, 0, ...tiles.splice(4, 1));
  return (
    <>
      <div className="section-line">
        <h2>Performance summary</h2>
        <button
          className="button ghost"
          onClick={() =>
            download(
              [k],
              Object.keys(k).map((key) => ({ key, label: key })),
              f.family + "-overview",
            )
          }
        >
          <Download size={15} /> Export overview
        </button>
      </div>
      <div className="metrics">
        {tiles.map(([label, value, caption, icon, accent]) => (
          <Metric key={label} {...{ label, value, caption, icon, accent }} />
        ))}
      </div>
      <div className="charts">
        <Card
          title="Sales performance"
          sub="Daily trend"
          action={
            <button className="button ghost" onClick={() => U(!units)}>
              {units ? "Units" : "Value (PKR)"} ⇄
            </button>
          }
        >
          <div className="chart">
            <ResponsiveContainer width="100%" height={270}>
              <AreaChart
                data={data.trend}
                margin={{ top: 16, right: 16, bottom: 2, left: 6 }}
              >
                <defs>
                  <linearGradient id="sales" x1="0" x2="0" y1="0" y2="1">
                    <stop offset="0%" stopColor="#2F78B8" stopOpacity={0.27} />
                    <stop
                      offset="95%"
                      stopColor="#2F78B8"
                      stopOpacity={0.015}
                    />
                  </linearGradient>
                </defs>
                <CartesianGrid
                  vertical={false}
                  stroke="#e7edf4"
                  strokeDasharray="4 4"
                />
                <XAxis
                  dataKey="date"
                  tickFormatter={(v: string) => v.slice(5)}
                  axisLine={false}
                  tickLine={false}
                  tick={{ fill: "#6a7b91", fontSize: 11 }}
                  minTickGap={20}
                />
                <YAxis
                  tickFormatter={short}
                  tickLine={false}
                  axisLine={false}
                  tick={{ fill: "#6a7b91", fontSize: 11 }}
                  width={50}
                />
                <Tooltip
                  formatter={(v: number) =>
                    units ? [num(v), "Units"] : [money(v, 2), "Sales"]
                  }
                  labelFormatter={(v: string) => dateText(v)}
                />
                <Area
                  type="monotone"
                  dataKey={units ? "sold" : "sales_value"}
                  stroke="#2468A2"
                  strokeWidth={2.7}
                  fill="url(#sales)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card
          title="Sell-through by subcategory"
          sub="Actual · weighted by supply"
        >
          {data.categories.slice(0, 5).map((x: Row) => (
            <BarLine
              key={x.subcategory}
              name={x.subcategory}
              value={pct(x.sell_through)}
              ratio={x.sell_through}
            />
          ))}
        </Card>
      </div>
      <State busy={mix.busy} err={mix.err} />
      {m && <Mix f={f} revision={revision} m={m} data={data} family={f.family} />}
      {f.family === "Shoes" && (
        <Card title="Size performance" sub="Net units by size">
          <ResponsiveContainer width="100%" height={190}>
            <BarChart
              data={data.sizes.filter((r: Row) => r.invent_size !== "Unmapped")}
            >
              <XAxis dataKey="invent_size" />
              <YAxis />
              <Tooltip />
              <Bar
                dataKey="sold"
                name="Net units"
                fill="#285587"
                radius={[5, 5, 0, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </Card>
      )}
      <Card
        title="Top Performing Designs"
        action={
          <button className="link" onClick={() => go("Product catalogue")}>
            View catalogue →
          </button>
        }
      >
        <Table
          rows={products.data?.rows || []}
          columns={[
            {
              key: "images",
              label: "Photo",
              format: (v: any) =>
                v[0] ? (
                  <img
                    width="44"
                    height="48"
                    style={{ objectFit: "contain" }}
                    src={v[0].url}
                  />
                ) : (
                  "—"
                ),
            },
            { key: "name", label: "Design" },
            { key: "design", label: "Code" },
            { key: "sold", label: "Units" },
            { key: "sales_value", label: "Net sales", format: money },
            { key: "sell_through", label: "Actual ST", format: pct },
          ]}
          name="top_designs"
        />
      </Card>
      {(k.missing_stock || k.negative_stock) > 0 && (
        <div className="notice subtle">
          <AlertCircle size={16} />
          <span>
            {num(k.missing_stock)} item/store records missing stock ·{" "}
            {num(k.negative_stock)} negative stock records. Review coverage
            before using the ratios.
          </span>
        </div>
      )}
      <Card
        title="Top-performing stores"
        sub="Ranked by net sales · weighted ASP"
        action={
          <button className="button ghost" onClick={() => go("Store ASP")}>
            View store ASP <ArrowRight size={15} />
          </button>
        }
      >
        <Table rows={data.stores} columns={salesColumns} name="top_stores" />
      </Card>
    </>
  );
}
function BarLine({ name, value, ratio }: any) {
  return (
    <div className="barline">
      {name}
      <b>{value}</b>
      <div>
        <i
          style={{ width: Math.min(100, Math.max(0, ratio * 100 || 0)) + "%" }}
        />
      </div>
    </div>
  );
}
function StoreLeaders({f,revision}:any){
  const [expanded,setExpanded]=useState(false);
  const {data,busy,err}=useApi<Row>(query('/store-leaders',{...f,revision}));
  return <Card title="Top & bottom stores" sub={data?data.eligible+" of "+data.total+" eligible · ST · 100+ supply":"Sell-through · 100+ supply"}>
    <State busy={busy} err={err}/>
    {data&&<>
      <div className="leader-list">
        {["top","bottom"].map(k=><div key={k} className={"leader11 "+k}>
          <strong>{k==="top"?"Top stores":"Bottom stores"}</strong>
          {!data[k].length&&<p>{k==="top"?"No qualifying positive rates":data.eligible===1?"Only one store qualifies. Clear filters to compare more stores.":"No qualifying stores. Try a wider selection."}</p>}
          {data[k].slice(0,expanded?5:2).map((r:Row)=><div key={r.location_id} title={r.location_id+" · "+num(r.ranking_units)+" sold / "+num(r.ranking_supply)+" supply · "+r.ranking_pairs+"/"+r.ranking_scope+" records · "+r.missing_or_invalid_stock+" stock exceptions"}>
            <BarLine name={r.store} value={pct(r.ranking_st)} ratio={r.ranking_st}/>
          </div>)}
        </div>)}
      </div>
      {(data.top.length>2||data.bottom.length>2)&&<button className="leader-more" aria-expanded={expanded} onClick={()=>setExpanded(!expanded)}>{expanded?"Show fewer stores":"Show full ranking groups"}</button>}
      <small style={{overflowWrap:"anywhere"}}>{data.source} · 0–100%</small>
      {data.total>data.eligible&&<details className="leader-why"><summary>Why {data.total-data.eligible} excluded?</summary>
        {Object.entries(data.excluded).map(([reason,n])=><div key={reason}>{reason} · {String(n)}</div>)}
      </details>}
    </>}
  </Card>
}
function Mix({ m, data, family, f, revision }: any) {
  const sizes = data.sizes.filter((x: Row) => x.invent_size !== "Unmapped");
  return (
    <>
      <div className="third">
        <Card title="Subcategory performance">
          {data.categories.slice(0, 5).map((x: Row) => (
            <BarLine
              key={x.subcategory}
              name={x.subcategory}
              value={money(x.sales_value)}
              ratio={x.sales_value / data.categories[0].sales_value}
            />
          ))}
        </Card>
        <StoreLeaders f={f} revision={revision}/>
        <Card title="Inventory health" sub="Item and store records">
          {m.stock.map((x: number, i: number) => (
            <BarLine
              key={i}
              name={["In stock", "Out of stock", "Negative", "Missing"][i]}
              value={num(x)}
              ratio={x / m.stock.reduce((a: number, b: number) => a + b, 0)}
            />
          ))}
        </Card>
      </div>
      <div className="charts">
        <Card title="Colour performance" sub="Net units">
          {m.colors.map((x: Row) => (
            <BarLine
              key={x.invent_color}
              name={x.invent_color}
              value={num(x.sold)}
              ratio={x.sold / m.colors[0].sold}
            />
          ))}
        </Card>
        {family === "Shoes" ? (
          <Card title="Store vs Size Matrix" sub="Net units · leading sizes">
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Store</th>
                    {sizes.map((x: Row) => (
                      <th key={x.invent_size}>{x.invent_size}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {m.stores.slice(0, 12).map((x: Row) => (
                    <tr key={x.store_name}>
                      <td>{x.store_name}</td>
                      {sizes.map((s: Row) => {
                        const v = m.matrix.find(
                          (z: Row) =>
                            z.store_name === x.store_name &&
                            z.invent_size === s.invent_size,
                        )?.sold;
                        return (
                          <td
                            key={s.invent_size}
                            style={{
                              background:
                                "rgba(40,85,135," +
                                Math.min(
                                  0.48,
                                  ((v || 0) / Math.max(1, m.matrix[0]?.sold)) *
                                    0.48,
                                ) +
                                ")",
                            }}
                          >
                            {num(v)}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        ) : (
          <Card title="Bag sales by store">
            {m.stores.slice(0, 6).map((x: Row) => (
              <BarLine
                key={x.store_name}
                name={x.store_name}
                value={money(x.sales_value)}
                ratio={x.sales_value / m.stores[0].sales_value}
              />
            ))}
          </Card>
        )}
      </div>
    </>
  );
}
function Gallery({ images, name }: any) {
  const [idx, I] = useState(0),
    [broken, B] = useState(false);
  useEffect(() => {
    I(0);
    B(false);
  }, [images?.[0]?.url]);
  const pics = images || [];
  const current = pics[idx];
  function step(n: number) {
    I((idx + n + pics.length) % pics.length);
    B(false);
  }
  return (
    <div className="gallery">
      <div className="image-frame">
        {current && !broken ? (
          <img
            src={current.url}
            alt={name + " · " + current.colour}
            onError={() => B(true)}
            loading="lazy"
            referrerPolicy="no-referrer"
          />
        ) : (
          <div className="image-empty">
            <ImageOff size={29} />
            <span>Photo unavailable</span>
          </div>
        )}
        {pics.length > 1 && (
          <>
            <button
              className="photo-nav left"
              aria-label="Previous variant photo"
              onClick={() => step(-1)}
            >
              <ChevronLeft size={18} />
            </button>
            <button
              className="photo-nav right"
              aria-label="Next variant photo"
              onClick={() => step(1)}
            >
              <ChevronRight size={18} />
            </button>
            <span className="photo-counter">
              {idx + 1} / {pics.length}
            </span>
          </>
        )}
      </div>
      {current && (
        <div className="photo-label">
          {current.colour} ·{" "}
          {current.source_item_id !== current.item_id
            ? "Design/colour reference"
            : "Item " + current.item_id}
        </div>
      )}
    </div>
  );
}
function Catalogue({ f, meta, revision, initial }: any) {
  const [search, S] = useState(initial),
    [by, B] = useState("item"),
    [sort, T] = useState("sales_value"),
    [page, P] = useState(1),
    [view, V] = useState("grid"),
    [detail, D] = useState<Row | null>(null);
  const [term, Term] = useState(initial);
  useEffect(() => {
    const id = setTimeout(() => Term(search), 250);
    return () => clearTimeout(id);
  }, [search]);
  useEffect(() => {
    P(1);
  }, [term, by, sort, JSON.stringify(f)]);
  const result = useApi<Row>(
    query("/catalogue", {
      ...f,
      by,
      sort,
      page,
      limit: meta.settings.cards,
      search: term,
      revision,
    }),
  );
  const rows = result.data?.rows || [],
    total = result.data?.total || 0;
  return (
    <>
      <div className="catalogue-controls">
        <div className="search">
          <Search size={17} />
          <input
            placeholder="Search design, item or product…"
            value={search}
            onChange={(e) => S(e.target.value)}
          />
        </div>
        <div className="segmented">
          <button
            className={by === "design" ? "chosen" : ""}
            onClick={() => B("design")}
          >
            Design
          </button>
          <button
            className={by === "item" ? "chosen" : ""}
            onClick={() => B("item")}
          >
            Item
          </button>
        </div>
        <Select
          label="Sort by"
          value={sort}
          options={[
            { label: "Highest net sales", value: "sales_value" },
            { label: "Most units sold", value: "sold" },
            { label: "On hand", value: "on_hand" },
            { label: "Sell-through", value: "sell_through" },
          ]}
          onChange={T}
        />
        <div className="segmented">
          <button
            aria-label="Grid view"
            className={view === "grid" ? "chosen" : ""}
            onClick={() => V("grid")}
          >
            <Grid2X2 size={17} />
          </button>
          <button
            aria-label="Table view"
            className={view === "table" ? "chosen" : ""}
            onClick={() => V("table")}
          >
            <List size={17} />
          </button>
        </div>
      </div>
      <State
        busy={result.busy}
        err={result.err}
        empty={!!result.data && !total}
      />
      {result.data && (
        <>
          <div className="result-line">
            <b>
              {num(total)} {by === "design" ? "designs" : "items"}
            </b>
            <span>
              Page {page} of{" "}
              {Math.max(1, Math.ceil(total / meta.settings.cards))}
            </span>
          </div>
          {view === "table" ? (
            <Card title="Product register">
              <Table
                rows={rows}
                columns={[
                  { key: "design", label: "Design" },
                  { key: "name", label: "Product" },
                  { key: "sold", label: "Sold", format: num },
                  { key: "on_hand", label: "On hand", format: num },
                  { key: "sell_through", label: "Actual ST", format: pct },
                  { key: "sales_value", label: "Net sales", format: money },
                ]}
                name="products"
              />
            </Card>
          ) : (
            <div className="product-grid">
              {rows.map((r: Row) => (
                <article className="product-card" key={r.family + "-" + r.key}>
                  <Gallery images={r.images} name={r.name} />
                  <div className="product-body">
                    <div className="product-meta">
                      <span>
                        {r.family} / {r.subcategory}
                      </span>
                      <span>
                        {r.variant_count} SKU{r.variant_count !== 1 ? "s" : ""}
                      </span>
                    </div>
                    <h3>{r.name}</h3>
                    <p className="design-code">
                      {r.design} {by === "item" ? " · " + r.item_id : ""}
                    </p>
                    <strong>{money(r.retail_price)}</strong>
                    <div className="product-kpis catalogue-kpis">
                      <div>
                        <small>Receiving</small>
                        <b>{num(r.receiving)}</b>
                      </div>
                      <div>
                        <small>Sold</small>
                        <b>{num(r.sold)}</b>
                      </div>
                      <div>
                        <small>On hand</small>
                        <b>{num(r.on_hand)}</b>
                      </div>
                      <div>
                        <small>Flush out</small>
                        <b>{pct(r.sell_through)}</b>
                      </div>
                    </div>
                    {(r.missing_stock || r.negative_stock) > 0 && (
                      <p className="help stock-warning">
                        Stock coverage incomplete · review actual ST
                      </p>
                    )}
                    <div className="progress">
                      <span
                        style={{
                          width:
                            Math.min(
                              100,
                              Math.max(0, (r.sell_through || 0) * 100),
                            ) + "%",
                        }}
                      />
                    </div>
                    <button
                      className="button primary full"
                      onClick={() => D(r)}
                    >
                      View performance <ArrowRight size={15} />
                    </button>
                  </div>
                </article>
              ))}
            </div>
          )}
          <div className="pagination">
            <button
              className="button ghost"
              disabled={page === 1}
              onClick={() => P(page - 1)}
            >
              <ChevronLeft size={16} /> Previous
            </button>
            <span>
              {page} / {Math.max(1, Math.ceil(total / meta.settings.cards))}
            </span>
            <button
              className="button primary"
              disabled={page * meta.settings.cards >= total}
              onClick={() => P(page + 1)}
            >
              Next <ChevronRight size={16} />
            </button>
          </div>
        </>
      )}
      {detail && (
        <ProductDetail row={detail} f={f} by={by} close={() => D(null)} />
      )}
    </>
  );
}
function ProductDetail({ row, f, by, close, prediction }: any) {
  const result = useApi<Row>(
    query(prediction?"/prediction-detail":"/product", { ...f, key: row.key, by, family: row.family }),
  );
  return (
    <div className="overlay" onClick={close}>
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Product details"
        className="detail-drawer"
        onClick={(e) => e.stopPropagation()}
      >
        <button className="button primary drill-back" onClick={close}>← Back</button>
        <div className="drawer-head">
          <div>
            <span className="eyebrow">{row.design}</span>
            <h2>{row.name}</h2>
          </div>
          <button
            className="icon-btn"
            onClick={close}
            aria-label="Close product details"
          >
            <X />
          </button>
        </div>
        <div className="drawer-summary">
          <Gallery images={row.images} name={row.name} />
          <div>
            <Metric
              label="Actual sell-through"
              value={pct(row.sell_through)}
              caption="Recorded supply base"
              icon={TrendingUp}
            />
            <div className="product-kpis">
              <div>
                <small>Sold</small>
                <b>{num(row.sold)}</b>
              </div>
              <div>
                <small>On hand</small>
                <b>{num(row.on_hand)}</b>
              </div>
            </div>
          </div>
        </div>
        <State busy={result.busy} err={result.err} />
        {result.data && (
          <>
            {prediction&&<div className="plan-totals"><div><small>Expected units</small><h2>{num(row.expected_units)}</h2></div><div><small>Remaining forecast</small><h2>{num(row.remaining_units)}</h2></div></div>}
            {by==='design'&&<Card title="Item and variant performance"><Table rows={result.data.variants} columns={variantCols.filter(c=>c.key!=='status')} name="variants"/></Card>}
            <Card title="Cross-store performance"><Table rows={result.data.stores} columns={storeCols} name="product_stores"/></Card>
          </>
        )}
        <div className="controls">
          {by==='item'&&<IstButton f={f} id={row.item_id}/>}
          <button className="button primary" onClick={()=>planLink(f,'demand',by,row.key)}>Open demand planning <ArrowRight size={16}/></button>
        </div>
      </div>
    </div>
  );
}
function Asp({ f, meta, revision }: any) {
  const [top, T] = useState(meta.settings.top),
    [scope, S] = useState("retail"),
    [store, U] = useState("All"),
    [breakdown, B] = useState("subcategory"),
    [min, M] = useState(1);
  const r = useApi<Row>(
    query("/asp", { ...f, scope, top, minimum: min, revision }),
  );
  const detail = useApi<Row>(
    query("/asp/detail", {
      ...f,
      store: f.store === "All" ? store : f.store,
      scope,
      breakdown,
      revision,
    }),
  );
  const columns = [
    { key: "rank", label: "Rank" },
    salesColumns[0],
    salesColumns[1],
    { key: "profile", label: "Store profile" },
    ...salesColumns.slice(2),
  ];
  return (
    <>
      <div className="catalogue-controls">
        <Select
          label="Location scope"
          value={scope}
          options={[
            { value: "retail", label: "Retail branches" },
            { value: "all", label: "All locations" },
          ]}
          onChange={S}
        />
        <Select
          label="Stores"
          value={String(top)}
          options={[10, 20, 30, 0].map((n) => ({
            value: String(n),
            label: n ? "Top " + n : "All stores",
          }))}
          onChange={(v: string) => T(Number(v))}
        />
        <label className="select">
          <span>Minimum net units</span>
          <input
            type="number"
            min={1}
            value={min}
            onChange={(e) => M(Math.max(1, Number(e.target.value)))}
          />
        </label>
      </div>
      <State busy={r.busy} err={r.err} />
      {r.data && (
        <>
          <div className="metrics three">
            <Metric
              label="Weighted ASP"
              value={money(r.data.weighted_asp, 2)}
              caption="Eligible stores in selected period"
              icon={Wallet}
            />
            <Metric
              label="Eligible stores"
              value={num(r.data.eligible)}
              caption="Positive net units and valid sales"
              icon={Store}
              accent="teal"
            />
            <Metric
              label="Excluded stores"
              value={num(r.data.excluded)}
              caption="Incomplete data or below minimum"
              icon={AlertCircle}
              accent="gold"
            />
          </div>
          <Card
            title="Store ranking"
            sub="Highest sales value first. ASP is net sales including tax divided by net units."
          >
            <Table rows={r.data.rows} columns={columns} name="store_asp" />
          </Card>
          <div className="section-line">
            <h2>What drives store ASP?</h2>
          </div>
          <div className="catalogue-controls">
            <Select
              label="Store"
              value={f.store === "All" ? store : f.store}
              options={[
                { value: "All", label: "All stores" },
                ...r.data.stores.map((x: Row) => ({
                  value: x.location_id,
                  label: x.store_name,
                })),
              ]}
              onChange={U}
            />
            <div className="segmented">
              <button
                className={breakdown === "subcategory" ? "chosen" : ""}
                onClick={() => B("subcategory")}
              >
                Subcategory
              </button>
              <button
                className={breakdown === "design" ? "chosen" : ""}
                onClick={() => B("design")}
              >
                Design
              </button>
            </div>
          </div>
          <State busy={detail.busy} err={detail.err} />
          {detail.data && (
            <Card title="Product mix & selling price">
              <Table
                rows={detail.data.rows}
                columns={[
                  { key: "family", label: "Category" },
                  { key: "subcategory", label: "Subcategory" },
                  ...(breakdown === "design"
                    ? [{ key: "design", label: "Design" }]
                    : []),
                  { key: "sold", label: "Net units", format: num },
                  {
                    key: "sales_value",
                    label: "Net sales",
                    format: (v: any) => money(v, 2),
                  },
                  { key: "asp", label: "ASP", format: (v: any) => money(v, 2) },
                  { key: "status", label: "Status" },
                ]}
                name="asp_breakdown"
              />
            </Card>
          )}
        </>
      )}
    </>
  );
}
function Admin({ me, meta, done }: any) {
  const [data, D] = useState<Row | null>(null),
    [values, V] = useState({ days: 15, top: 10, cards: 12 }),
    [msg, M] = useState(""),
    [err, E] = useState(""),
    [busy, B] = useState(false);
  const reload = () =>
    api<Row>("/admin")
      .then((x) => {
        D(x);
        V(x.settings);
      })
      .catch((e) => E(e.message));
  useEffect(() => {
    reload();
  }, []);
  async function action(refresh: boolean) {
    B(true);
    M("");
    E("");
    try {
      await api(refresh ? "/admin/refresh" : "/admin/settings", {
        method: refresh ? "POST" : "PUT",
        headers: { "X-CSRF-Token": me.csrf },
        ...(refresh ? {} : { body: JSON.stringify(values) }),
      });
      M(
        refresh
          ? "Reporting cache refreshed and validated."
          : "Workspace preferences saved.",
      );
      done();
      await reload();
    } catch (e: any) {
      E(e.message);
    } finally {
      B(false);
    }
  }
  return (
    <>
      <div className="page-heading">
        <div>
          <span className="eyebrow">ADMINISTRATION</span>
          <h1>Workspace settings</h1>
          <p>
            Manage reporting preferences and data availability. Source data is
            read-only.
          </p>
        </div>
        <div className="admin-badge">
          <ShieldCheck size={17} /> Admin
        </div>
      </div>
      {err && <div className="notice error">{err}</div>}
      {msg && (
        <div className="notice success">
          <CheckCircle2 size={18} />
          {msg}
        </div>
      )}
      <div className="admin-grid">
        <Card
          title="Shared display preferences"
          sub="Defaults for the product team's workspace"
        >
          {data && (
            <>
              <div className="admin-fields">
                <Select
                  label="Default reporting period"
                  value={String(values.days)}
                  options={[7, 15, 30, 60, 90].map((v) => ({
                    value: String(v),
                    label: v + " days",
                  }))}
                  onChange={(v: string) =>
                    V((x) => ({ ...x, days: Number(v) }))
                  }
                />
                <Select
                  label="Default store ranking"
                  value={String(values.top)}
                  options={[10, 20, 30].map((v) => ({
                    value: String(v),
                    label: "Top " + v,
                  }))}
                  onChange={(v: string) => V((x) => ({ ...x, top: Number(v) }))}
                />
                <Select
                  label="Catalogue cards per page"
                  value={String(values.cards)}
                  options={[6, 12, 18, 24].map((v) => ({
                    value: String(v),
                    label: String(v),
                  }))}
                  onChange={(v: string) =>
                    V((x) => ({ ...x, cards: Number(v) }))
                  }
                />
              </div>
              <button
                className="button primary"
                disabled={busy}
                onClick={() => action(false)}
              >
                Save preferences
              </button>
            </>
          )}
        </Card>
        <Card
          title="Reporting connection"
          sub="Read-only query and source validation"
        >
          <dl>
            <dt>Source</dt>
            <dd>{meta?.source || "Unavailable"}</dd>
            <dt>Sales through</dt>
            <dd>{meta ? dateText(meta.last_date) : "—"}</dd>
            <dt>Stock snapshot</dt>
            <dd>
              {meta?.inventory_date
                ? dateText(meta.inventory_date)
                : "Unconfirmed"}
            </dd>
            <dt>Source rows</dt>
            <dd>{num(meta?.row_count)}</dd>
          </dl>
          <button
            className="button primary"
            disabled={busy}
            onClick={() => action(true)}
          >
            <RefreshCw size={16} /> Refresh source
          </button>
          <p className="help">
            Refreshes reporting data only. Forecast training and ERP imports run
            independently.
          </p>
        </Card>
      </div>
      <Card
        title="Administrator activity"
        sub="Recent settings and data refresh actions"
      >
        <Table
          rows={data?.audit || []}
          columns={[
            { key: "at", label: "UTC timestamp" },
            { key: "actor", label: "Account ID" },
            { key: "action", label: "Action" },
            { key: "detail", label: "Details" },
          ]}
          name="audit"
        />
      </Card>
      <Card title="Access control" sub="Managed through Microsoft Entra ID">
        <p className="help">
          Retail.Admin can modify workspace settings. Retail.Viewer has
          read-only access to retail reports. Assign application roles in the
          company tenant; role management is deliberately server-side.
        </p>
      </Card>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
