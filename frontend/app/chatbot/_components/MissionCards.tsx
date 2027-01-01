'use client';

import React, { useState } from 'react';
import {
  Shield,
  ShieldCheck,
  AlertTriangle,
  TrendingUp,
  Plane,
  FileText,
  ChevronDown,
  ChevronRight,
  Zap,
  Users,
  MapPin,
  Wind,
  Eye,
  Battery,
  CheckCircle2,
  XCircle,
  Radio,
  Sliders,
  Layers,
  Sparkles,
  Activity,
  Play,
  ArrowUpRight,
  BarChart2,
} from 'lucide-react';

import { useCardText } from './cardText';

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

/* ── Types ──────────────────────────────────────────────────────────────────── */
interface MissionCard {
  type: string;
  title: string;
  icon?: string;
  [key: string]: any;
}

interface MissionCardsProps {
  cards: Array<Record<string, any>>;
  riskLevel?: string | null;
  activeSpecialists?: string[];
  autonomousTriggers?: string[];
}

/* ── Colour maps ────────────────────────────────────────────────────────────── */
const RISK_CONFIG: Record<string, { bg: string; border: string; text: string; glow: string; label: string }> = {
  critical: {
    bg: 'from-rose-950/60 to-rose-900/30',
    border: 'border-rose-500/40',
    text: 'text-rose-400',
    glow: 'shadow-rose-500/10',
    label: '🔴 CRITICAL',
  },
  high: {
    bg: 'from-orange-950/60 to-orange-900/30',
    border: 'border-orange-500/40',
    text: 'text-orange-400',
    glow: 'shadow-orange-500/10',
    label: '🟠 HIGH',
  },
  moderate: {
    bg: 'from-yellow-950/60 to-yellow-900/30',
    border: 'border-yellow-500/40',
    text: 'text-yellow-400',
    glow: 'shadow-yellow-500/10',
    label: '🟡 MODERATE',
  },
  low: {
    bg: 'from-emerald-950/60 to-emerald-900/30',
    border: 'border-emerald-500/40',
    text: 'text-emerald-400',
    glow: 'shadow-emerald-500/10',
    label: '🟢 LOW',
  },
  unknown: {
    bg: 'from-slate-900/60 to-slate-800/30',
    border: 'border-slate-500/40',
    text: 'text-slate-300',
    glow: 'shadow-slate-500/10',
    label: '⚪ NOT CONFIRMED',
  },
};

const CLASSIFICATION_CONFIG: Record<string, { bg: string; text: string; label: string }> = {
  hazardous: { bg: 'bg-rose-500/15', text: 'text-rose-400', label: 'HAZARDOUS' },
  investigation: { bg: 'bg-orange-500/15', text: 'text-orange-400', label: 'INVESTIGATION' },
  advisory: { bg: 'bg-emerald-500/15', text: 'text-emerald-400', label: 'ADVISORY' },
};

const ICON_MAP: Record<string, React.ReactNode> = {
  shield: <Shield className="w-4 h-4" />,
  'shield-check': <ShieldCheck className="w-4 h-4" />,
  'alert-triangle': <AlertTriangle className="w-4 h-4" />,
  'trending-up': <TrendingUp className="w-4 h-4" />,
  plane: <Plane className="w-4 h-4" />,
  'file-text': <FileText className="w-4 h-4" />,
};

/* ── Individual card renderers ──────────────────────────────────────────────── */

function StatusCard({ card }: { card: MissionCard }) {
  const t = useCardText();
  const risk = RISK_CONFIG[card.risk_level] || RISK_CONFIG.low;
  return (
    <div className={`rounded-xl border ${risk.border} bg-gradient-to-br ${risk.bg} p-4 shadow-lg ${risk.glow}`}>
      <div className="flex items-center justify-between mb-3">
        <div className="flex items-center gap-2">
          <div className={`p-1.5 rounded-lg bg-well/20 ${risk.text}`}>
            <Shield className="w-5 h-5" />
          </div>
          <span className="text-xs font-bold uppercase tracking-wider text-zinc-400">{t('Mission Status')}</span>
        </div>
        <span className={`text-sm font-bold ${risk.text}`}>{t(risk.label)}</span>
      </div>
      <p className="text-sm font-medium text-zinc-200 leading-relaxed">{card.headline}</p>
      {card.location && (
        <div className="flex items-center gap-1.5 mt-2 text-xs text-zinc-500">
          <MapPin className="w-3 h-3" />
          <span>{card.location}</span>
        </div>
      )}
    </div>
  );
}

function AnalysisAgentCard({ card }: { card: MissionCard }) {
  const t = useCardText();
  const [expanded, setExpanded] = useState(false);
  const sevMap: Record<string, { bg: string; text: string }> = {
    hazardous: { bg: 'bg-rose-500/15', text: 'text-rose-400' },
    critical: { bg: 'bg-rose-500/15', text: 'text-rose-400' },
    elevated: { bg: 'bg-amber-500/15', text: 'text-amber-400' },
    normal: { bg: 'bg-emerald-500/15', text: 'text-emerald-400' },
  };
  const sevConfig = sevMap[card.severity || 'normal'] || { bg: 'bg-zinc-500/15', text: 'text-zinc-400' };

  return (
    <div className="rounded-xl border border-amber-500/20 bg-gradient-to-br from-amber-950/30 to-zinc-900/50 p-4">
      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center gap-2">
          <div className="p-1.5 rounded-lg bg-amber-500/10 text-amber-400">
            <AlertTriangle className="w-4 h-4" />
          </div>
          <span className="text-xs font-bold uppercase tracking-wider text-zinc-400">{t(card.station_day ? 'CPCB station readings' : 'Anomaly Intelligence')}</span>
        </div>
        {!card.station_day && (
          <span className={`text-[10px] px-2 py-0.5 rounded-full font-bold uppercase ${sevConfig.bg} ${sevConfig.text}`}>
            {t(card.severity || 'normal')}
          </span>
        )}
      </div>

      <div className="grid grid-cols-3 gap-3 mt-3">
        {(card.station_day
          ? [
              [Math.round(card.station_day.mean), '24 h average (µg/m³)'],
              [card.station_day.worst, 'Worst hour (µg/m³)'],
              [card.station_day.stations, 'Stations'],
            ]
          : [
              [card.anomaly_count || 0, 'Anomalies'],
              [card.hotspot_count || 0, 'Hotspots'],
              [card.affected_area_km2 || '—', 'km² affected'],
            ]
        ).map(([value, label]) => (
          <div key={label} className="text-center">
            <div className="text-lg font-bold text-zinc-100">{value}</div>
            <div className="text-[10px] text-zinc-500">{t(label as string)}</div>
          </div>
        ))}
      </div>

      {card.population_exposed != null && (
        <div className="flex items-center gap-1.5 mt-3 px-2 py-1.5 rounded-lg bg-rose-500/10 border border-rose-500/15">
          <Users className="w-3 h-3 text-rose-400" />
          <span className="text-xs text-rose-300">{card.population_exposed.toLocaleString()} {t('people exposed above CPCB limit')}</span>
        </div>
      )}

      {card.sources && card.sources.length > 0 && (
        <div className="flex flex-wrap gap-1.5 mt-2">
          {card.sources.map((s: string) => (
            <span key={s} className="text-[10px] px-2 py-0.5 rounded-full bg-zinc-800 border border-zinc-700 text-zinc-400">
              {t(s).replace('_', ' ')}
            </span>
          ))}
        </div>
      )}

      {card.summary && (
        <button
          onClick={() => setExpanded(!expanded)}
          className="flex items-center gap-1 mt-2 text-[11px] text-zinc-500 hover:text-zinc-300 transition-colors"
        >
          {expanded ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
          {t(expanded ? 'Hide details' : 'Show details')}
        </button>
      )}
      {expanded && card.summary && (
        <div className="mt-2 text-xs text-zinc-400 leading-relaxed border-t border-zinc-800 pt-2 whitespace-pre-wrap">
          {card.summary}
        </div>
      )}
    </div>
  );
}

function ForecastCard({ card }: { card: MissionCard }) {
  const t = useCardText();
  const trendConfig: Record<string, { icon: React.ReactNode; text: string; label: string }> = {
    rising: { icon: <TrendingUp className="w-3 h-3" />, text: 'text-rose-400', label: '↑ RISING' },
    falling: { icon: <TrendingUp className="w-3 h-3 rotate-180" />, text: 'text-emerald-400', label: '↓ FALLING' },
    stable: { icon: <Radio className="w-3 h-3" />, text: 'text-blue-400', label: '→ STABLE' },
    unknown: { icon: <Radio className="w-3 h-3" />, text: 'text-zinc-500', label: '? UNKNOWN' },
  };
  const trend = trendConfig[card.trend] || trendConfig.unknown;

  return (
    <div className="rounded-xl border border-blue-500/20 bg-gradient-to-br from-blue-950/30 to-zinc-900/50 p-4">
      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center gap-2">
          <div className="p-1.5 rounded-lg bg-blue-500/10 text-blue-400">
            <TrendingUp className="w-4 h-4" />
          </div>
          <span className="text-xs font-bold uppercase tracking-wider text-zinc-400">{t('Forecast Intelligence')}</span>
        </div>
        <span className={`text-[10px] px-2 py-0.5 rounded-full font-bold ${trend.text} bg-well/30`}>
          {t(trend.label)}
        </span>
      </div>
      {card.wind_speed != null && (
        <div className="grid grid-cols-2 gap-3 mt-3">
          <div className="flex items-center gap-2">
            <Wind className="w-3.5 h-3.5 text-zinc-500" />
            <div>
              <div className="text-sm font-medium text-zinc-200">
                {card.wind_speed} m/s
              </div>
              <div className="text-[10px] text-zinc-500">{t('Wind speed')}</div>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-3.5 h-3.5 text-zinc-500" />
            <div>
              <div className="text-sm font-medium text-zinc-200">{card.alert_count || 0}</div>
              <div className="text-[10px] text-zinc-500">{t('Active alerts')}</div>
            </div>
          </div>
        </div>
      )}
      {card.summary && (
        <p className="mt-3 text-xs text-zinc-400 leading-relaxed whitespace-pre-wrap">{card.summary}</p>
      )}
    </div>
  );
}

function ComplianceCard({ card }: { card: MissionCard }) {
  const t = useCardText();
  const cls = CLASSIFICATION_CONFIG[card.classification] || CLASSIFICATION_CONFIG.advisory;
  return (
    <div className="rounded-xl border border-indigo-500/20 bg-gradient-to-br from-indigo-950/30 to-zinc-900/50 p-4">
      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center gap-2">
          <div className="p-1.5 rounded-lg bg-indigo-500/10 text-indigo-400">
            <ShieldCheck className="w-4 h-4" />
          </div>
          <span className="text-xs font-bold uppercase tracking-wider text-zinc-400">{t('Regulatory Compliance')}</span>
        </div>
        <span className={`text-[10px] px-2 py-0.5 rounded-full font-bold uppercase ${cls.bg} ${cls.text}`}>
          {t(cls.label)}
        </span>
      </div>
      <div className="grid grid-cols-2 gap-2 mt-3">
        <div className="flex items-center gap-1.5 px-2 py-1.5 rounded-lg bg-well/20">
          <span className={`text-[10px] font-bold ${card.cpcb_status === 'EXCEEDED' ? 'text-rose-400' : card.cpcb_status === 'NOT ASSESSED' ? 'text-zinc-500' : 'text-emerald-400'}`}>
            CPCB
          </span>
          <span className="text-[10px] text-zinc-400">{t(card.cpcb_status)}</span>
        </div>
        <div className="flex items-center gap-1.5 px-2 py-1.5 rounded-lg bg-well/20">
          <span className={`text-[10px] font-bold ${card.who_status === 'EXCEEDED' ? 'text-rose-400' : card.who_status === 'NOT ASSESSED' ? 'text-zinc-500' : 'text-emerald-400'}`}>
            WHO
          </span>
          <span className="text-[10px] text-zinc-400">{t(card.who_status)}</span>
        </div>
      </div>
      {card.recommended_actions && card.recommended_actions.length > 0 && (
        <div className="mt-3 space-y-1">
          <span className="text-[10px] text-zinc-500 uppercase font-bold">{t('Actions')}</span>
          {card.recommended_actions.slice(0, 3).map((action: string, i: number) => (
            <div key={i} className="text-[11px] text-zinc-400 leading-snug pl-1">
              {action}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function DroneCard({ card }: { card: MissionCard }) {
  const t = useCardText();
  const [badge, tone] = ({
    go: ['GO', 'text-emerald-400 bg-emerald-500/15'],
    no_go: ['NO-GO', 'text-rose-400 bg-rose-500/15'],
    not_needed: ['Not needed', 'text-emerald-400 bg-emerald-500/15'],
    recommended: ['Flight suggested', 'text-amber-400 bg-amber-500/15'],
    permission: ['Needs permission', 'text-amber-400 bg-amber-500/15'],
    check_visibility: ['Check visibility', 'text-amber-400 bg-amber-500/15'],
  } as Record<string, [string, string]>)[card.status] ?? ['Not checked', 'text-zinc-400 bg-zinc-500/15'];
  const StatusDot = ({ ok }: { ok: boolean | null }) =>
    ok === null ? <span className="w-3 text-center text-zinc-500" title={t('Not checked')}>–</span> : ok ? <CheckCircle2 className="w-3 h-3 text-emerald-400" /> : <XCircle className="w-3 h-3 text-rose-400" />;

  return (
    <div className="rounded-xl border border-teal-500/20 bg-gradient-to-br from-teal-950/30 to-zinc-900/50 p-4">
      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center gap-2">
          <div className="p-1.5 rounded-lg bg-teal-500/10 text-teal-400">
            <Plane className="w-4 h-4" />
          </div>
          <span className="text-xs font-bold uppercase tracking-wider text-zinc-400">{t('Drone Reconnaissance')}</span>
        </div>
        <span className={`text-[10px] px-2 py-0.5 rounded-full font-bold ${tone}`}>{t(badge)}</span>
      </div>
      {card.status !== 'not_needed' && (
        <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 mt-3">
          <div className="flex items-center gap-2 text-xs text-zinc-300">
            <StatusDot ok={card.vlos_ok} /> <Eye className="w-3 h-3 text-zinc-500" /> VLOS
          </div>
          <div className="flex items-center gap-2 text-xs text-zinc-300">
            <StatusDot ok={card.airspace_ok} /> <Shield className="w-3 h-3 text-zinc-500" /> {t('Airspace')}
          </div>
          <div className="flex items-center gap-2 text-xs text-zinc-300">
            <StatusDot ok={card.battery_ok} /> <Battery className="w-3 h-3 text-zinc-500" /> {t('Battery')}
          </div>
          <div className="flex items-center gap-2 text-xs text-zinc-300">
            <StatusDot ok={card.weather_ok} /> <Wind className="w-3 h-3 text-zinc-500" /> {t('Weather')}
          </div>
        </div>
      )}
      {card.flight_plan_count > 0 && (
        <div className="mt-2 text-[11px] text-zinc-500">
          {card.flight_plan_count} {t('flight plan(s) generated').replace('(s)', card.flight_plan_count > 1 ? 's' : '')}
        </div>
      )}
      {card.summary && (
        <p className="mt-2 text-xs text-zinc-400 leading-relaxed whitespace-pre-line">{card.summary.replace(/\*\*/g, '')}</p>
      )}
    </div>
  );
}

function ReportCard({ card }: { card: MissionCard }) {
  const t = useCardText();
  return (
    <div className="rounded-xl border border-violet-500/20 bg-gradient-to-br from-violet-950/30 to-zinc-900/50 p-4">
      <div className="flex items-center gap-2 mb-2">
        <div className="p-1.5 rounded-lg bg-violet-500/10 text-violet-400">
          <FileText className="w-4 h-4" />
        </div>
        <span className="text-xs font-bold uppercase tracking-wider text-zinc-400">{t('Documentation')}</span>
        <span className="text-[10px] px-2 py-0.5 rounded-full bg-violet-500/15 text-violet-400 font-bold">
          {t(card.report_type === 'auto_generated_hazardous' ? 'AUTO-GENERATED' : 'GENERATED')}
        </span>
      </div>
      {card.summary && <p className="text-xs text-zinc-400 leading-relaxed">{card.summary.replace(/\*\*/g, '')}</p>}
    </div>
  );
}

/* ── Feature 1: Ensemble Confidence Card ───────────────────────────────────── */

const ENSEMBLE_MODELS = { xgboost: 'XGBoost', random_forest: 'Random Forest', lightgbm: 'LightGBM' };

function EnsembleCard({ card }: { card: MissionCard }) {
  const t = useCardText();
  return (
    <div className="rounded-xl border border-cyan-500/30 bg-gradient-to-br from-cyan-950/30 via-zinc-900/60 to-zinc-900/80 p-4 shadow-lg shadow-cyan-500/5">
      <div className="flex items-center gap-2 mb-3">
        <div className="p-1.5 rounded-lg bg-cyan-500/15 border border-cyan-500/30 text-cyan-400">
          <Layers className="w-4 h-4" />
        </div>
        <div>
          <span className="text-xs font-bold uppercase tracking-wider text-zinc-300">{t('Model Ensemble')}</span>
          <div className="text-[10px] text-zinc-400">{t('Three models that make the satellite map finer')}</div>
        </div>
      </div>

      <dl className="grid grid-cols-3 gap-2 mb-3">
        {Object.entries(ENSEMBLE_MODELS).map(([key, name]) => (
          <div key={key} className="p-2 rounded-lg bg-surface border border-zinc-800 text-center">
            <dt className="text-[10px] text-zinc-400">{name}</dt>
            <dd className="text-xs font-semibold text-zinc-200 mt-0.5">{Math.round(card.weights[key] * 100)}% {t('weight')}</dd>
            <dd className="text-[10px] text-zinc-400 font-mono">R² {card.model_r2[key].toFixed(2)}</dd>
          </div>
        ))}
      </dl>

      <p className="text-[11px] text-zinc-300 leading-relaxed pt-2 border-t border-zinc-800/60">
        {t(
          'Together: R² {r} on days kept out of training. On this day the models differ by {s}%. This scores the satellite column, not the ground-level values.',
          { r: card.r2.toFixed(2), s: card.spread_pct },
        )}
      </p>
    </div>
  );
}

/* ── Feature 2: Why the AI Decided This (SHAP Card) ────────────────────────── */

function XAICard({ card }: { card: MissionCard }) {
  const t = useCardText();
  const [showPlot, setShowPlot] = useState(false);
  const contributors = card.top_contributors || [];

  return (
    <div className="rounded-xl border border-amber-500/30 bg-gradient-to-br from-amber-950/20 via-zinc-900/60 to-zinc-900/80 p-4 shadow-lg shadow-amber-500/5">
      <div className="flex items-center justify-between mb-3">
        <div className="flex items-center gap-2">
          <div className="p-1.5 rounded-lg bg-amber-500/15 border border-amber-500/30 text-amber-400">
            <Sparkles className="w-4 h-4" />
          </div>
          <div>
            <span className="text-xs font-bold uppercase tracking-wider text-zinc-300">{t('Why the AI Decided This')}</span>
            <div className="text-[10px] text-zinc-500">{t('TreeSHAP Mathematical Explainability')}</div>
          </div>
        </div>
        <span className="text-[10px] px-2 py-0.5 rounded-full font-mono bg-amber-500/15 text-amber-300 border border-amber-500/30">
          {t('SHAP Explained')}
        </span>
      </div>

      {/* Human-readable executive summary */}
      {card.executive_summary && (
        <div className="p-2.5 rounded-lg bg-surface border border-amber-500/20 mb-3 text-xs text-amber-200/90 leading-relaxed font-medium">
          💡 &quot;{card.executive_summary}&quot;
        </div>
      )}

      {/* Top feature attribution bars */}
      <div className="space-y-2 mb-3">
        {contributors.slice(0, 4).map((c: any) => {
          const isUp = c.direction === 'increases_no2';
          return (
            <div key={c.feature} className="space-y-1">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-zinc-300 flex items-center gap-1.5">
                  <span className={`w-1.5 h-1.5 rounded-full ${isUp ? 'bg-rose-400' : 'bg-emerald-400'}`} />
                  {c.feature_label}
                </span>
                <span className="font-mono text-zinc-400 text-[10px]">
                  {isUp ? '+' : ''}{c.shap_value} µg/m³ (<strong className={isUp ? 'text-rose-400' : 'text-emerald-400'}>{c.percentage}%</strong>)
                </span>
              </div>
              <div className="w-full h-1.5 rounded-full bg-zinc-800 overflow-hidden">
                <div
                  className={`h-full rounded-full ${isUp ? 'bg-rose-500' : 'bg-emerald-500'}`}
                  style={{ width: `${Math.min(100, c.percentage * 2)}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>

      {/* Waterfall toggle */}
      <div className="pt-2 border-t border-zinc-800/80 flex items-center justify-between">
        <button
          onClick={() => setShowPlot(!showPlot)}
          className="flex items-center gap-1.5 text-xs font-medium text-amber-400 hover:text-amber-300 transition-colors cursor-pointer"
        >
          <BarChart2 className="w-3.5 h-3.5" />
          <span>{t(showPlot ? 'Hide SHAP Waterfall Chart' : 'View SHAP Waterfall Plot')}</span>
        </button>
        <span className="text-[10px] text-zinc-500 font-mono">TreeExplainer Game Theory</span>
      </div>

      {showPlot && (card.waterfall_chart_url || card.bar_chart_url) && (
        <div className="mt-3 p-2 rounded-lg bg-well/40 border border-zinc-800 overflow-hidden animate-in fade-in duration-200">
          <img
            src={card.waterfall_chart_url || card.bar_chart_url}
            alt="SHAP Explanation Waterfall Plot"
            className="w-full h-auto rounded border border-zinc-800"
          />
        </div>
      )}
    </div>
  );
}

/* ── Feature 3: What-If Scenario Simulator Card with Live Sliders ──────────── */

function ScenarioSimulatorCard({ card }: { card: MissionCard }) {
  const t = useCardText();
  const request = card.request;
  const [trafficCut, setTrafficCut] = useState(Math.round((1 - request.traffic_emission_factor) * 100));
  const [windMultiplier, setWindMultiplier] = useState<number>(request.wind_speed_factor);
  const [industrialCut, setIndustrialCut] = useState(Math.round((1 - request.industrial_emission_factor) * 100));
  const [rainMm, setRainMm] = useState<number>(request.rainfall_mm_h);
  const [isSimulating, setIsSimulating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [impact, setImpact] = useState(card.impact);

  // Same endpoint, area and day as the first result; only the sliders change
  const handleSimulate = async () => {
    setIsSimulating(true);
    setError(null);
    try {
      const token = localStorage.getItem('access_token');
      const res = await fetch(`${API_BASE}/api/v1/simulator/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...(token ? { Authorization: `Bearer ${token}` } : {}) },
        body: JSON.stringify({
          ...request,
          traffic_emission_factor: 1 - trafficCut / 100,
          industrial_emission_factor: 1 - industrialCut / 100,
          wind_speed_factor: windMultiplier,
          rainfall_mm_h: rainMm,
        }),
      });
      if (!res.ok) throw new Error(`Simulator returned ${res.status}`);
      const data = await res.json();
      if (data.status !== 'success') throw new Error(data.message);
      setImpact(data.impact);
    } catch (err) {
      console.error('Chat simulation failed:', err);
      setError('The simulation failed, so the result below is from the last run. Try again.');
    } finally {
      setIsSimulating(false);
    }
  };

  return (
    <div className="rounded-xl border border-indigo-500/30 bg-gradient-to-br from-indigo-950/20 via-zinc-900/60 to-zinc-900/80 p-4 shadow-lg shadow-indigo-500/5">
      <div className="flex items-center justify-between mb-3">
        <div className="flex items-center gap-2">
          <div className="p-1.5 rounded-lg bg-indigo-500/15 border border-indigo-500/30 text-indigo-400">
            <Sliders className="w-4 h-4" />
          </div>
          <div>
            <span className="text-xs font-bold uppercase tracking-wider text-zinc-300">{t('Scenario Simulator')}</span>
            <div className="text-[10px] text-zinc-500">{request.region_name}, {request.observation_date}</div>
          </div>
        </div>
        <span className="text-[10px] px-2 py-0.5 rounded-full font-mono bg-indigo-500/15 text-indigo-300 border border-indigo-500/30">
          {t('What-If Engine')}
        </span>
      </div>

      <p className="text-xs text-zinc-300 mb-3 leading-relaxed">{impact.executive_summary}</p>
      {card.estimated && (
        <p className="text-[11px] text-amber-200 mb-3">
          {t('Cloudy day: NO₂ is estimated by the downscaling model, not observed.')}
        </p>
      )}

      {/* Sliders Panel */}
      <div className="p-3 rounded-lg bg-surface border border-zinc-800 space-y-3 mb-3">
        <div className="flex items-center justify-between text-[11px] font-semibold text-zinc-300 uppercase tracking-wide">
          <span>{t('Policy Control Sliders')}</span>
          <span className="text-[10px] text-indigo-400 font-mono">{t('Live Interventions')}</span>
        </div>

        {/* Traffic slider */}
        <div className="space-y-1">
          <div className="flex justify-between text-xs text-zinc-400">
            <span>{t('Vehicular Traffic Reduction')}</span>
            <span className="font-mono text-indigo-400">-{trafficCut}%</span>
          </div>
          <input
            type="range"
            min="0"
            max="80"
            step="5"
            value={trafficCut}
            onChange={(e) => setTrafficCut(Number(e.target.value))}
            className="w-full h-1.5 bg-zinc-700 rounded-lg appearance-none cursor-pointer accent-indigo-500"
          />
        </div>

        {/* Industrial cut slider */}
        <div className="space-y-1">
          <div className="flex justify-between text-xs text-zinc-400">
            <span>{t('Industrial Stack Curtailment')}</span>
            <span className="font-mono text-amber-400">-{industrialCut}%</span>
          </div>
          <input
            type="range"
            min="0"
            max="80"
            step="5"
            value={industrialCut}
            onChange={(e) => setIndustrialCut(Number(e.target.value))}
            className="w-full h-1.5 bg-zinc-700 rounded-lg appearance-none cursor-pointer accent-amber-500"
          />
        </div>

        {/* Wind speed multiplier */}
        <div className="space-y-1">
          <div className="flex justify-between text-xs text-zinc-400">
            <span>{t('Wind Speed Multiplier')}</span>
            <span className="font-mono text-cyan-400">{windMultiplier.toFixed(1)}x</span>
          </div>
          <input
            type="range"
            min="0.5"
            max="2.0"
            step="0.1"
            value={windMultiplier}
            onChange={(e) => setWindMultiplier(Number(e.target.value))}
            className="w-full h-1.5 bg-zinc-700 rounded-lg appearance-none cursor-pointer accent-cyan-500"
          />
        </div>

        {/* Rain mm */}
        <div className="space-y-1">
          <div className="flex justify-between text-xs text-zinc-400">
            <span>{t('Rainfall Washout Rate')}</span>
            <span className="font-mono text-blue-400">{rainMm} mm/h</span>
          </div>
          <input
            type="range"
            min="0"
            max="25"
            step="1"
            value={rainMm}
            onChange={(e) => setRainMm(Number(e.target.value))}
            className="w-full h-1.5 bg-zinc-700 rounded-lg appearance-none cursor-pointer accent-blue-500"
          />
        </div>

        <button
          onClick={handleSimulate}
          disabled={isSimulating}
          className="w-full py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-semibold text-xs flex items-center justify-center gap-1.5 cursor-pointer shadow-md transition-all active:scale-[0.99] disabled:opacity-50"
        >
          <Play className="w-3.5 h-3.5 fill-current" />
          <span>{t(isSimulating ? 'Simulating Plume Dispersion…' : 'Run What-If Scenario')}</span>
        </button>
      </div>

      {error && <p role="alert" className="mb-2 text-xs text-rose-300">{t(error)}</p>}

      {/* Result of the last run */}
      <dl className="grid grid-cols-2 gap-2 pt-2 border-t border-zinc-800">
        {[
          ['Peak NO₂', `${impact.baseline_peak_no2} → ${impact.simulated_peak_no2} µg/m³`],
          ['Peak change', `${impact.peak_no2_change_pct > 0 ? '+' : ''}${impact.peak_no2_change_pct}%`],
          ['Area average', `${impact.baseline_mean_no2} → ${impact.simulated_mean_no2} µg/m³`],
          [
            'People above WHO limit',
            impact.simulated_who_exposed_pop == null
              ? t('No data')
              : `${impact.baseline_who_exposed_pop.toLocaleString()} → ${impact.simulated_who_exposed_pop.toLocaleString()}`,
          ],
        ].map(([label, value]) => (
          <div key={label} className="p-2 rounded-lg bg-surface border border-zinc-800">
            <dt className="text-[10px] text-zinc-400">{t(label)}</dt>
            <dd className="text-xs font-bold font-mono text-zinc-100 mt-0.5">{value}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-2 text-[10px] text-zinc-400 leading-relaxed">
        {t(
          'Runs on the stored ground-level map. The share of NO₂ from traffic and industry is a fixed assumption, so treat this as illustrative.',
        )}
      </p>
    </div>
  );
}

/* ── Pipeline visualiser ───────────────────────────────────────────────────── */

function PipelineBar({ specialists }: { specialists: string[] }) {
  const t = useCardText();
  const allNodes = ['analysis', 'forecast', 'compliance', 'drone', 'report'];
  return (
    <div className="flex items-center gap-1 mb-3">
      <div className="flex items-center gap-0.5 px-2 py-1 rounded-lg bg-zinc-800/50 border border-zinc-700/50">
        {allNodes.map((node, i) => {
          const active = specialists.includes(node);
          return (
            <React.Fragment key={node}>
              {i > 0 && <div className="w-3 h-px bg-zinc-700" />}
              <div
                className={`px-1.5 py-0.5 rounded text-[9px] font-mono uppercase tracking-wider ${
                  active
                    ? 'bg-blue-500/15 text-blue-400 border border-blue-500/20'
                    : 'text-zinc-600'
                }`}
              >
                {node.slice(0, 4)}
              </div>
            </React.Fragment>
          );
        })}
      </div>
      {specialists.length > 0 && (
        <span className="text-[9px] text-zinc-600 ml-1">{specialists.length} {t('agent(s) active').replace('(s)', specialists.length > 1 ? 's' : '')}</span>
      )}
    </div>
  );
}

/* ── Trigger badges ────────────────────────────────────────────────────────── */

function TriggerBadges({ triggers }: { triggers: string[] }) {
  const t = useCardText();
  if (!triggers.length) return null;
  return (
    <div className="flex flex-wrap gap-1.5 mb-3">
      {triggers.map((trigger) => (
        <div key={trigger} className="flex items-center gap-1 px-2 py-0.5 rounded-full bg-amber-500/10 border border-amber-500/20">
          <Zap className="w-2.5 h-2.5 text-amber-400" />
          <span className="text-[9px] font-mono text-amber-400">{t(trigger).replace(/_/g, ' ')}</span>
        </div>
      ))}
    </div>
  );
}

/* ── Main export ───────────────────────────────────────────────────────────── */

export default function MissionCards({
  cards,
  riskLevel,
  activeSpecialists = [],
  autonomousTriggers = [],
}: MissionCardsProps) {
  if (!cards || cards.length === 0) return null;

  const CARD_RENDERERS: Record<string, React.ComponentType<{ card: MissionCard }>> = {
    status: StatusCard,
    ensemble: EnsembleCard,
    xai: XAICard,
    analysis: AnalysisAgentCard,
    forecast: ForecastCard,
    simulator: ScenarioSimulatorCard,
    compliance: ComplianceCard,
    drone: DroneCard,
    report: ReportCard,
  };

  return (
    <div className="mt-3 space-y-2">
      {/* Pipeline visualiser */}
      {activeSpecialists.length > 0 && <PipelineBar specialists={activeSpecialists} />}

      {/* Autonomous triggers */}
      {autonomousTriggers.length > 0 && <TriggerBadges triggers={autonomousTriggers} />}

      {/* Cards */}
      {cards.map((card, i) => {
        const Renderer = CARD_RENDERERS[card.type];
        if (!Renderer) return null;
        return <Renderer key={`${card.type}-${i}`} card={card as MissionCard} />;
      })}
    </div>
  );
}
