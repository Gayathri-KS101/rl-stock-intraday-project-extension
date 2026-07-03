from live.data_feed import fetch_candles, LiveBuffer, test_connection

print("--- Testing Yahoo Finance connectivity ---")
ok = test_connection()

if ok:
    print()
    print("--- Fetching last 5 candles ---")
    candles = fetch_candles(n_candles=5)
    for c in candles:
        print(f"  {c['date'].strftime('%Y-%m-%d %H:%M')}  |  Close: {c['close']:>10,.2f}")

    print()
    buf = LiveBuffer()
    all_c = fetch_candles(n_candles=44)
    buf.bulk_load(all_c)
    print(f"Buffer ready : {buf.is_ready()}  ({len(buf)}/44 candles)")
    print(f"Latest NIFTY : {buf.latest_price():,.2f}")
    print()
    print("ALL GOOD - Yahoo Finance data feed is working!")
