# TinyStories GRPO Alignment

[English](README.md) · **繁體中文** · [日本語](README.ja.md)

如果故事開頭隻字未提「熊」，語言模型能學會主動把熊寫進故事嗎？這個專案使用 **群組相對策略最佳化（GRPO）** 微調 [TinyStories-33M](https://huggingface.co/roneneldan/TinyStories-33M)，比較兩種獎勵設計，並觀察啟用或關閉機率比裁剪（clipping）後，模型生成的故事有何變化。

微調前後，我都用相同的 3 個故事開頭進行評估，讓模型針對每個開頭各續寫 25 篇故事。**採用語意獎勵並啟用裁剪後，75 篇故事中提到熊的篇數從 6 篇增加到 65 篇**（8.0% → 86.7%）。即使換成訓練時沒用過的開頭「Late one night」，25 篇中提到熊的篇數也從 2 篇增加到 20 篇。這組訓練結果來自單一隨機種子。

![種子 17 的結果。稀疏獎勵兩組都命中 55 篇，語意獎勵啟用裁剪時命中 65 篇，關閉時為 40 篇。](docs/assets/mentions.svg)

[實驗結果](docs/experiments.md) · [GRPO 數學推導](docs/methods.md) · [離線分析筆記本](analysis.ipynb) · [重現實驗](docs/reproducing.md)

## 當整組故事都沒提到熊，模型還能學到什麼？

模型會針對同一個開頭續寫 16 篇故事。GRPO 將每篇故事的獎勵減去組內平均，再用組內標準差調整尺度，得到**優勢值（advantage）**。優勢值的正負決定了模型該提高或降低生成這段文字的機率。

- **稀疏獎勵（Sparse）** 只檢查續寫內容是否出現完整的單字 `bear` 或 `bears`，不分大小寫。出現就得 1 分，否則得 0 分。若整組都沒出現，所有故事的優勢值就都是 0。
- **語意獎勵（Dense）** 使用 [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) 計算每篇續文與「bear」的餘弦相似度。即使沒有任何一篇提到這個字，故事之間仍可能有分數差異。

![取出同一組的前四篇故事做示範。稀疏獎勵的優勢值全為 0，語意獎勵則分別為 −1.67、+0.31、+0.43、+0.94。](docs/assets/advantages.svg)

為了單獨觀察評分方式的影響，我使用五個隨機種子，讓尚未微調的模型生成 **400 篇故事**，每篇都用兩種獎勵評分。依照訓練時的設定，每 16 篇分成一組。25 組中，有 **12 組**的稀疏獎勵全部為零。改用語意獎勵後，**每一組**都出現了分數差異。這項[配對實驗](docs/experiments.md#reward-ties-before-training)衡量模型在訓練前有多少機會從組內差異學習。

## 裁剪改變了什麼？

每批故事都會用來更新模型四次。隨著策略更新，某個詞元的生成機率可能遠高於最初取樣時的機率。裁剪會限制繼續提高該機率對最佳化目標的貢獻。[實作](grpo.py)中的機率比裁剪範圍是 0.8 到 1.2。

採用語意獎勵時，啟用裁剪讓命中篇數從 **40 篇提高至 65 篇**。稀疏獎勵的兩組則同樣命中 **55 篇**。但讀過模型生成的故事，就能看出只算命中篇數的侷限。

> She loved to play with her dolls and teddy bears.

這句[模型生成的文字](docs/results/seed17/examples.json)足以拿到稀疏獎勵的滿分，整篇故事的主角卻是小女孩 Lily。反覆使用「bear」的故事也會得分。如果把目標字詞占全文單字數 8% 以上的故事從命中篇數中扣除，並維持分母不變，稀疏獎勵兩組的結果就會變成 **啟用裁剪 46/75、關閉裁剪 54/75**。這個差距說明評估標準會影響結論，故事品質仍需另外評估。

## 在本機執行

只需 Python 3.10 以上版本與標準函式庫，即可重新計算已保存的結果。

```bash
python scripts/analyze_results.py --probe docs/results/signal.json
```

若想執行測試並試跑四種訓練設定，請先啟用虛擬環境。首次訓練會下載兩個模型。

```bash
python -m pip install -e '.[semantic]'
python -m unittest discover -v
python scripts/run_experiments.py --smoke
```

完整訓練、多種子實驗與圖表生成方式請參閱[實驗重現指南](docs/reproducing.md)。

## 專案背景

這個專案源自 Cornell CS 4789/5789。課程提供模型載入、評估與實驗輔助程式。我負責實作[詞元對數機率與 GRPO](grpo.py)、[兩種獎勵函數](rewards.py)與[策略更新](train.py)，並完成四組對照實驗。[實驗腳本](scripts/)也支援配對評分、匯出結果及離線驗證。
