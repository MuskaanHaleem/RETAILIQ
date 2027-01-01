# IDEAS Retail Intelligence V12

See DEPLOY.md for Windows verification, VPS setup and release checks. This bundle contains confidential preview data.
 
## V12 overview chart
The first two top and bottom stores appear together. Select Show full ranking groups for up to five per group. Expand the exclusion count to review eligibility. For the database chart only, stocked items with no transactions contribute their stock if all calendar dates appear in the network sales feed. This assumes complete store feeds. An incomplete store feed may mimic zero sales. The original V94 saved reports take precedence for supported dates. The database calculation is an adaptation for other periods. The eligibility minimum remains 100 units.

This version restores the original React interface. There is no embedded Streamlit window. The Python API serves the prebuilt React site on one local port.

1. Stop earlier app terminals with Ctrl+C. Leave your original files intact.
2. Extract the folder so the launcher is at C:\Projects\IDEAS_Retail_ML\IDEAS_Retail_V12\Start-V12.cmd. The parent project must have the original .env, data and reports folders.
3. Double-click Start-V12.cmd. Keep its terminal open. The first start installs Python 3.12 dependencies in a separate local environment. Open http://127.0.0.1:5173 and use Ctrl+F5 if needed. No Node setup is required for this launcher.
4. Select Shoes or Bags, then Store-wise. Explore designs opens that store's design cards. Explore items opens the selected design in that store. Compare across stores keeps the item and family and clears the store and profile for the network comparison. Use the back buttons to return.
5. Store-wise, Design-wise and Item-wise default to 1–15 December 2026 when the original complete V94 dec15_adaptive manifest exists. The sales date in the site header refers to the database. The store panel identifies the saved run. Other periods use recorded sales only. The saved report uses known allocated units divided by pooled net sold plus closing inventory. Forecast coverage counts item-store pairs. No saved forecast means no expected percentage. Saved store cards show coverage and gap in place of sales and ASP because the saved quantity file does not establish net sales value. Use Store ASP for database sales and ASP.

Start-V12.cmd uses local database credentials and runs without Microsoft sign-in on loopback only. Do not expose it on a public server. Start-Preview.cmd is the older demo launcher with separate sample data. The saved run and database are not included.

## Reconciliation
After starting V12, double-click Reconcile-V12.cmd. It writes comparison.txt in this folder. This read-only check compares the latest 15-day window in the database with the original V94 calculation functions on the same rows, then checks saved December 1–15 store, item and design aggregates against the V94 loader. Missing forecasts stay blank. The check stops on a mismatch or missing report. A match with both values blank does not establish forecast availability. Run python verify.py --snapshot to repeat the bundled snapshot check only. The demand calculation comparison uses the same daily sales inputs on both sides. It cannot validate the separate Notebook 20 source export, completeness of the database or forecast accuracy.

## Performance rankings
Choose Shoes or Bags → Performance rankings. Apply the reporting dates and any product or store filters. The ranking controls below those filters update immediately.
- To plan replenishment, choose Designs → Net units sold → Top → 10. Use Explore on a design to select Sizes for shoes or Colours for bags. Explore a size or colour to see Stores. Back restores the previous ranking.
- To investigate stock that is moving slowly, use Bottom by Sell-through with In stock and a minimum supply such as 10 units. Stock with no net sales is a separate filter. Zero net units can also mean returns offset sales.
- For store reviews choose Stores and rank by Net sales. Choose a store profile above to compare similar locations. Explore a store by subcategory, design or size.
- Export downloads all ranked rows, including later pages. Ties use label and then ID. Top and Bottom are ordered within the selected filters. All removes the result limit.
- These rankings use database sales for the selected dates and the latest imported inventory. The inventory date may differ from the sales cutoff. Blank sales stay unknown. A recorded sales total divided by net sales units plus signed known on-hand units gives the reporting sell-through. Groups with stock exceptions are flagged, with their reporting amounts visible outside the sell-through leaderboard. Sales totals include returns. The report does not infer lost sales from zero stock.

Preview check on December 1–15, 2026: IFS-PMP26-002 sold 16 units. Size 38 sold 6. The store quantities for size 38 total 6. This is the bundled dataset, not a live database validation.

### V12 verification
Use Net units sold to see reported ratios beside sales, including partial inventory groups. Sell-through ordering excludes Review data and defaults to at least 10 supply. Choose 1 to include low volume. When all inventory readings are missing, V94 reporting arithmetic can give 100% on positive sales. That percentage does not establish a stockout. Filtered sales and the latest inventory can have different dates.

IST uses V94 saved December routes, not the old rolling estimate. If no qualifying run exists, the report explains why. No inventory is moved. The live verifier needs the parent project files. Snapshot tests use bundled data only. See the evidence directory for the checks performed.
