# Data provenance

Financial Mathematics course data, supplied with the assignment materials. The file
`stockdata(2).csv` contains MSFT, IBM, SBUX, AAPL, GSPC and Date. The project keeps only Date
and GSPC (S&P 500 index closes). The file does not establish an upstream vendor. There
are no option quotes, order records, holdings or mandate calendars. This is a course-use
extract. Do not treat it as licensed for public redistribution.

Input SHA-256: `60bf505fec160ce05ba959382adee32ea6e53ce14fe22886db27c58fe1b0d26b`.

Extract SHA-256 for LF line endings: `e6a62bd03040b2a7b04f567cf29e24e074aa16dd0070a86d41d92e8208d05c37`.

## Extraction

```python
import pandas as pd
frame = pd.read_csv("stockdata(2).csv", dtype=str)
frame[["Date", "GSPC"]].to_csv("data/gspc.csv", index=False, lineterminator="\n")
```

All 2,306 rows are preserved in order, 2007-01-03 through 2016-03-01, with unique dates
and positive prices. There is no interpolation across weekends. Each return is the log
price difference between adjacent closes. The end date assigns a return to the
training sample (2007–2011, n=1259) or holdout (2012–2016, n=1046). The threshold uses
the training 0.01 quantile with linear interpolation. Volatility uses the sample SD
and square-root-of-252 convention.

---

*Zhilin Andrew used ChatGPT for formatting, editing and drafting parts of the text.*
