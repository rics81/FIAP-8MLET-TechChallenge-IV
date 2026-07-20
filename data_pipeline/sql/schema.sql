-- ============================================================
-- Tech Challenge Fase 04 - ITSA4 Stock Price Predictor (LSTM)
-- Schema: companies + stock_prices
-- ============================================================

-- Companies: one row per tracked ticker
create table companies (
    id          bigint generated always as identity primary key,
    ticker      text not null unique,
    name        text,
    active      boolean not null default true,
    created_at  timestamptz not null default now()
);

-- Stock prices: daily OHLCV + technical indicators per company/date.
-- Denormalized on purpose (indicators alongside OHLCV) — treated as a
-- feature-store table rather than strict 3NF, since indicators are
-- derived from rolling windows across prior rows, not from other
-- columns within the same row.
create table stock_prices (
    id          bigint generated always as identity primary key,
    company_id  bigint not null references companies(id),
    date        date not null,

    -- raw OHLCV
    open        numeric,
    high        numeric,
    low         numeric,
    close       numeric,
    adj_close   numeric,
    volume      bigint,

    -- momentum
    rsi_14      numeric,
    mfi_14      numeric,

    -- trend
    ema_9       numeric,
    ema_21      numeric,
    ema_200     numeric,
    macd_line   numeric,
    macd_signal numeric,
    macd_hist   numeric,

    -- volatility
    bb_upper    numeric,
    bb_middle   numeric,
    bb_lower    numeric,
    atr_14      numeric,

    -- volume-based
    obv         numeric,

    inserted_at timestamptz not null default now(),
    updated_at  timestamptz not null default now(),
    unique (company_id, date)
);

create index idx_stock_prices_company_date on stock_prices (company_id, date);