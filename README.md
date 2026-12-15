# 股市司令・全市場台股即時儀表板（市值 ≧ 50 億・iPhone 響應式）

免登入、無廣告橫幅、手機點開即看的台股自動更新儀表板。每個交易日下午 14:15 自動從證交所 OpenAPI 篩選市值 ≧ 50 億台幣標的，並發抓取最新大盤與個股行情，更新「原版大飆股 DNA」與「網友改版選股池（卦 4 階梯防守價＋日/60分 RSI(60) 53~57 甜蜜買點）」。

## 快速啟用步驟
1. 在 [GitHub New Repository](https://github.com/new) 建立 **Public** 專案（例如 `stock-commander-dashboard`），勾選 **Add a README file** 後按 **Create repository**。
2. 進入專案點 **Add file → Upload files**，解壓本壓縮檔後將全部檔案拖進去並按 **Commit changes**（若作業系統隱藏 `.github` 資料夾，請在檔案總管開啟「顯示隱藏項目」，或直接在 GitHub 點 **Add file → Create new file** 檔名輸入 `.github/workflows/update_dashboard.yml` 貼入排程內容）。
3. 進入 **Settings → Pages**：Source 選 `Deploy from a branch`，Branch 選 `main`、資料夾選 `/docs`，按 **Save**。
4. 約 1 分鐘後即可點開專屬免登入網址：`https://<你的GitHub帳號>.github.io/stock-commander-dashboard/`。
