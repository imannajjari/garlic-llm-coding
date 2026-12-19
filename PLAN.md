# PLAN — Garlic LLM «Coding-ready» برای PS4 (کانتکست بزرگ + سرعت)

هدف: یک نسخه‌ی سبک و سریع از garlic-llm روی Qwen3.5-9B (یا مدل جایگزینِ تأییدشده) که فقط برای
کار API/OpenCode بهینه شده: حذف هرچی رم/GPU بی‌کار می‌گیره، افزایش سرعت decode در کانتکست بلند، و کانتکست 64K.
محیط: PS4 jailbreak، اپ روی `/data`، بیلد با `build_chat.py` + OpenOrbis، آپلود با `--upload`.

---

## یافته‌های بررسی کد (مبنای برنامه)

### مصرف‌کننده‌های رم
| مورد | مقدار | نوع | تصمیم |
|---|---|---|---|
| بلوک وزن‌ها (9B) | ~4654 MiB | direct، دائمی | نمی‌شود حذف کرد (هسته‌ی کار) |
| KV cache TurboQuant | 264 MiB @32K / 528 MiB @64K | دائمی | نگه داریم — هدف، کانتکست بزرگ |
| وزن‌های دیکته (ASR/Parakeet) | ~338 MiB | **رم flexible، در 9B هنگامstartup لود می‌شود** (ui.c:414: «~20 MiB آزاد می‌گذارد») | **حذف در بیلد coding** → آزادسازی بزرگ |
| S3Gen TTS | 95 MiB | on-demand (lend) | حذف در بیلد coding |
| heap مایکروپایتون | تا 64 MiB | on-demand، بعد از run آزاد می‌شود | حذف ماژول + asset‌ها |
| cache مکالمه‌ی دیسک | quota 768 MiB / reserve 1024 MiB | دیسک + metadata رم | کوچک کردن پیش‌فرض برای API |
| `api_snap` + pin state | کوچک | رم | نگه داریم (کش مفید) |

### گلوگاه سرعت (تشخیص قطعی‌شده، از عددهای خود کنسول: engine_attn.inc:16-20)
- decode در کانتکست بلند: ~۲ms هزینه‌ی **ثابت per لایه** (dispatch + `CS_PARTIAL_FLUSH` + L2 acquire + merge،
  engine_attn.inc:168-174) → ×۸ لایه ≈ **~۱۶ms per توکن در هر کانتکستی**.
- شیب اسکن: ~۰.۶۳µs/position/layer ≈ **~۱٪ پهنای باند کنسول** (IPC≈۰.۱؛ ~۹۰٪ stall).
  ریشه‌ها در `shaders/attn_long_body.h`:
  1. یک wave به‌ازای هر SIMD (ATTN_WAVES_9B=72) → هر stall = SIMD بی‌کار.
  2. q از global داخل حلقه‌ی درونی لود می‌شود (~۲۵۶ لود ۱۶بایتی per تایل per lane؛ همه‌ی laneها یک آدرس).
  3. ~۳۸۴ LDS-read (LUT) + ۶-۸ barrier per تایل با occupancy=1.
  4. prefetch چهارتایی (`wr[4]`,`ur[4]`) latency DRAM را کامل پوشش نمی‌دهد.
- prefill compute-bound (~۶۲ tok/s) — با این فیکس‌ها بهتر نمی‌شود؛ توصیه‌های کش-side قبلی سر جایشان است.

---

## فاز ۰ — فورک روی GitHub
- [ ] `gh repo create imannajjari/garlic-llm-coding --private` (یا public — تصمیم کاربر) و push از remote موجود.
  نام پیشنهادی: `garlic-llm-coding`. اگر کاربر نام دیگری خواست همان.
- [ ] شاخه‌ی کار: `coding-ready`؛ commitهای فاز به فاز روی همان شاخه.

## فاز ۱ — بیلد slim (حذف رم/GPU اضافی)
هدف: `build_chat.py --coding` (فلگ جدید مثل `GARLIC_CODING` یا `GARLIC_SLIM`):
- [ ] حذف دیکته/ASR: بارگذاری وزن‌های ~338 MiB از flexible در startup حذف (مسیر `asr`/dictation در main.c/settings.inc)
      → ~338 MiB رم flexible آزاد برای KV بزرگ‌تر یا direct بیشتر.
- [ ] حذف voice mode/TTS (S3Gen، `engine_kv_lend`، `voice_tts.inc`) و R1 Run Python (`pyrun.c`، ماژول‌های `chat/assets/py`).
- [ ] حذف asset‌های بی‌کار از PKG: `s3g_voice*.bin`, `asr_*`, `t3*`, `tts_tok.bin`, `ja_kana.bin`, فونت‌های اضافه
      (کوچک شدن حجم PKG؛ رم را نه، ولی آپلود سریع‌تر).
- [ ] تنظیم پیش‌فرض‌های کش برای API-only: quota/reserve دیسک کوچک‌تر؛ `slots` متناسب 64K.
- [ ] بازتخصیص رم آزادشده: `pc/budget_9b.py` را با اعداد جدید به‌روز کن و KV را روی **64K** تثبیت کن
      (کرنل‌های 64K با `export_kernels_9b.py --blocks=8` ساخته می‌شوند → `kernels64.bin`).
- [ ] بررسی `mem_param.c`: آیا FLEX_MIB را می‌توان کم کرد (رم flexible حالا خالی‌تر است)؟
- [ ] UI را برای حالت coding ساده نگه دار (حالت API بدون صفحه‌ی voice/py) — یا دست‌نخورده بماند اگر حذف ماژول‌ها
      با `#ifdef` تمیز انجام می‌شود.

## فاز ۲ — سرعت decode (کرنل‌های attention)
به ترتیب اثر/ریسک (همه در `shaders/attn_long_body.h` + `attn_long.h` + `chat/engine_attn.inc`):
- [ ] **۲.۱ حذف flush+sweep سراسری per لایه**: شمارنده‌ی اتمیک per chunk (آخرین wave که به chunk رسید merge کند)
      یا fuse کردن merge. انتظار: **~-۱۶ms per توکن در همه‌ی کانتکست‌ها**. کم‌ریسک‌ترین برد.
- [ ] **۲.۲ q یک‌بار در LDS هر wave** (حذف ~۲۵۶ لود per تایل).
- [ ] **۲.۳ تایل ۱۲۸ موقعیتی** (`ATT_BLOCK`) → نصف barrierها/هزینه‌ی ثابت per موقعیت.
- [ ] **۲.۴ prefetch عمیق‌تر / double-buffer بین تایل‌ها** (پوشش latency DRAM با softmax تایل بعد).
- [ ] **۲.۵ (اختیاری، تصمیم کیفیت) fp16x2 packed FMA** — اعداد «to the bit» می‌شکنند.
- [ ] **۲.۶ (اختیاری، تصمیم محصول) پنجره‌ی attention برای 9B** با کرنل‌های موجود `attn_tqw_*` → هزینه‌ی اسکن روی
      `win` ثابت. افت کیفیت در کانتکست بلند؛ فقط با فلگ.
- معیار پذیرش: بنچ‌مارک روی کنسول — tok/s در ۱K/۸K/۱۴K/۳۲K قبل و بعد. هدف: 32K از ~۵ → **۱۳-۲۰ tok/s**، ۸K → **۲۵+**.

## فاز ۳ — مدل جایگزین (نتیجه‌ی ایجنت — بررسی شد)
خلاصه‌ی نتیجه (جزئیات در تاریخچه‌ی چت):
- **Qwen3.8-27B = همان Bonsai 2.5 27B** (README + HF تأیید: `base_model: Qwen/Qwen3.8-27B`) — یعنی اسلات
  27B از قبل همان مدل رو داره؛ 4-bit غیر ternaryش ~۱۴-۱۵ GiB → **ناممکن** (سقف ۴.۹ GiB).
- **هیچ مدل ۴-۳۰B وجود ندارد که هم‌زمان کانتکست بزرگ‌تر و سرعت بیشتر از 9B بده** — پاسخ صادقانه: 9B نقطه‌ی بهینه است.
- گزینه‌های واقعی، به ترتیب:
  1. **نگه‌داشتن Qwen3.5-9B** به‌عنوان پیش‌فرض (پایه‌ی همین برنامه).
  2. ** fine-tune از Qwen3.5-9B** (coding-focused یا abliterated) با همان shapes/tokenizer →
     effort کم (ساعت‌ها؛ پایپلاین اسکریپتی: `checkpoint.py` → Modal → `convert_9b_q4s.py` → `upload_model.py`).
     همان ۴۱ tok/s و ۳۲K/۶۵K و ۴.۳۲ GiB. بهترین مسیر «کیفیت بهتر» برای کاربر coding.
  3. **Bonsai 2.5 27B PTQ1_0 variant** (مثل AtomicChat Uncensored / Heretic) با `variant_27b.py --check` →
     effort ~۱ ساعت؛ ولی ۱۷ tok/s و ۳۲K — هر دو اولویت کاربر بدتر.
  4. **Qwen3.5-4B** (`--4b` موجود ولی منتشرنشده) اگر سرعت خام مهم‌تر از کیفیت است.
- ناممکن‌ها (صادقانه): Qwen3.8/3.5-27B ‏4-bit (رم)، 27B ternary بدون PTQ1_0 (کوئنتایزر در ریپو نیست)،
  هر MoE یا معماری غیر qwen3_5 (کرنل جدید لازم — هفته‌ها کار).
- ارزش یک بررسی ۱۰دقیقه‌ای: `sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF` (ادعای sparse attention ‏256K) —
  با `variant_27b.py --check` تست شود؛ ممکن است با فرض dense/window کنجترور نخواند.
- **تصمیم پیشنهادی برای کاربر: مدل 9B بماند؛ اگر کیفیت خواست، fine-tune کدینگ در فاز بعدی تبدیل شود.**

## فاز ۴ — تحویل
- [ ] `python build_chat.py --coding --upload` و تست روی کنسول: `/v1/models` (context_length=65536)،
      بنچ‌مارک سرعت، تست OpenCode واقعی.
- [ ]commit نهایی + push روی فورک + توضیح تغییرات در PR/README.

## ریسک‌ها
- تغییر عددی کرنل‌ها (۲.۵) کیفیت را می‌شکنه — فقط پشت فلگ.
- ۲.۱ باید با دقت به درستی `CS_PARTIAL_FLUSH`/acquire (فیکس correctness خطوط ۱۶۸-۱۷۵) برخورد کند؛
  جایگزین اتمیک باید guarantee همین ordering را بدهد.
- حذف ماژول‌ها با `#ifdef` انجام شود تا مسیر اصلی (chat/voice) خراب نشود — دو بیلد از یک کد.
- تأیید نهایی اعداد IPC/باند با counterهای روی کنسول؛ جهت مسئله قطعی است ولی اندازه‌ها استثناب شده‌اند.
