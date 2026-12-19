# 調査メモ（2026-12 時点）

## 1. 既存の練習器具

| 分類 | 製品例 | しくみ | 共鳴 | 音量 |
|---|---|---|---|---|
| 楽器とマウスピースの間に挟んで抵抗を足す | BERP、Brass Buzzer、バズィンガー（国内、チューバ用、2026年10月発送開始） | 横に穴やリングがあり、漏らす息の量で抵抗を調整する | なし | バズィングと同程度 |
| マウスピース単体で使う抵抗具 | BuzzzMaster、Buzz-R、MardiBrass、Warburton A.P.E. | 内部で空気の流れを絞る | なし | 小〜中 |
| 抵抗の少ないタイプ | Gerd Dowids Mack | ほぼ素通り | なし | 中 |
| 短い管 | Jo-Ral Shortcut、Best Brass Warm-Up Nano | 短い管と穴 | 弱い | 中 |
| 楽器＋練習用ミュート | 各社 | 楽器そのものが共鳴する | あり | 小さい（ただし楽器が必要） |

特許も同じ傾向で、抵抗を与えるもの（US4378724）や、管の中の玉の動きで息の流れを目で見るもの（US9299267）が中心です。
**「小さくて静かで、しかも共鳴がある」器具は見つからなかった。** ここがこのプロジェクトの狙い目です。

## 2. 研究で分かっていること（音響）

- **唇は管の共鳴に引き込まれて振動する。** 唇は振動のきっかけを作る部品で、音の高さは管の共鳴が決めます。マウスピースの入口で見た共鳴のピーク（入力インピーダンスのピーク）が「ハマる」感覚の正体です。
- **楽器なしのバズィングは別物。** 研究では、楽器を付けずに唇だけを振動させる状態は、楽器を吹くときとは別の振動の仕方として扱われています。
- **ミュートは吹き心地を変える。** トロンボーンにミュートを付けると共鳴ピークが1つ増え、一部の音が吹きにくくなります（Meurisse ほか）。この余分なピークを電子回路で打ち消す「アクティブミュート」の研究もあります。
- **未確認のこと。** バズィングと実際の演奏を筋電や超音波で比べた最近の研究は見つかっていません。**→ ChatGPT側での文献確認を歓迎します。**

## 3. ヤマハの分岐管構造（Venova、Trova）

- Trova（YTL-110）：B♭管、全長355 mm、重さ180 g、バルブなし。出せる音は記譜でC4・G4・C5・E5・G5・C6。
- 2本の分岐管で、円筒の管に円錐の管の共鳴を近似させ、トランペットの倍音列を出しています。
- 関連特許：JP5811541B2「管楽器の管体」。分岐管で円錐の管（高さLa、頂点までの距離Ra、断面積Sa）の共鳴を近似するもの。
- 管の長さ・太さ・分岐位置などの設計値は非公開です。ヤマハの公式ページと特許公報はClaude側の環境から開けなかったため、検索結果の要約に頼っています。**→ ChatGPT側で特許本文の式を確認してほしい。**

当プロジェクトへの応用を計算で検討した結果は [design-notes.md](design-notes.md) の第4節にあります。

## 出典

- BERP: https://www.jwpepper.com/B.E.R.P./10370104.item
- Mack: https://www.thomannmusic.com/gerd_dowids_mack_fuer_trompete.htm
- Brass Buzzer: https://www.hickeys.com/music/brass/trumpet/accessories/trumpet_practice_equipment/products/sku136650-brass-buzzertrumpet-mouthpiece-buzz-practice-tool.php
- BuzzzMaster: https://www.jwpepper.com/BuzzzMaster-by-David-O%27Neill/10292771.item
- Buzz-R: https://www.thomannmusic.com/markus_arnold_buzz_r_trumpet.htm
- Best Brass Nano reviews: https://www.thomann.co.uk/best_brass_warm_up_nano_mute_reviews.htm
- バズィンガー: https://tubassadors.thebase.in/items/66962000
- US4378724A: https://patents.google.com/patent/US4378724 / US9299267B2: https://patents.google.com/patent/US9299267
- Acoustical behavior of brass player's lips: https://www.researchgate.net/publication/15500340
- Minimal blowing pressure… (arXiv 2112.08751): https://arxiv.org/pdf/2112.08751
- Bromage PhD thesis (Edinburgh 2007): https://www.acoustics.ed.ac.uk/wp-content/uploads/Theses/Bromage_Seona__PhDThesis_UniversityOfEdinburgh_2007.pdf
- Meurisse et al., An active mute for the trombone: https://oro.open.ac.uk/44760/7/Meurisse_498a_Accepted_version.pdf
- Vocalizing mute (Acta Acustica 2025): https://acta-acustica.edpsciences.org/articles/aacus/full_html/2025/01/aacus240106/aacus240106.html
- Trova 仕様: https://usa.yamaha.com/products/musical_instruments/winds/casual_wind_instruments/trova/specs.html
- Trova 解説（note）: https://note.com/nagayamamusik/n/n82469a966d30
- JP5811541B2: https://patents.google.com/patent/JP5811541B2/ja
