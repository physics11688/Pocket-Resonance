# Pocket Resonance

トランペットのマウスピースに装着する、3Dプリント可能な小型共鳴練習器の開発プロジェクト。

単なる呼気抵抗ではなく、音響インピーダンスによる唇への圧力フィードバックを重視し、楽器に近い共鳴感と静音性の両立を目指す。

## A01 — 並列3空洞型（試作設計）

![A01 CAD preview](prototypes/A01/ResonanceTrainer-A01-preview.png)

- 外径約66 mm、長さ約94 mm（マウスピース・固定金具を除く）
- 3D有限体積法での固有モード推定：230.76、349.93、466.53 Hz
- [設計・印刷・組立手順](prototypes/A01/README.md)
- [OpenSCAD CADソース](prototypes/A01/model.scad)
- [STL（9ファイル）](prototypes/A01/stl/)
- [音響解析コード・結果](prototypes/A01/simulation/)

**現状はCADと数値計算による試作設計。実機の吹奏感、音量、Q値、唇との相互作用、耐久性・衛生性は未検証。**

## 次の開発課題

A02：分岐管構造も候補に加え、入力音響インピーダンス（振幅・位相）、共鳴ピーク、平均圧力損失、外部への音響放射を比較する。Yamaha TROVAの公開資料を参考にしつつ、Pocket Resonance独自の練習器として設計する。

- [Yamaha TROVA 公式発表](https://www.yamaha.com/ja/news_release/2026/26012301/)
- [分岐管の研究資料](https://conforg.fr/cfa2018/cdrom/data/articles/000232.pdf)

## 開発方針

- `main`：レビュー済みの設計・計算結果（実機で検証済みとは限らない）
- `develop`：次期設計・解析
- ChatGPTとClaudeは共通の[開発ルール](AGENTS.md)と[引き継ぎ記録](docs/HANDOFF.md)を参照する。
- 実測値と数値モデルによる推定を明確に区別する。
- 消音性能を実測し、実用上の吹奏抵抗や衛生・清掃性も確認する。

※ 公開リポジトリだが、ライセンスは未決定。
