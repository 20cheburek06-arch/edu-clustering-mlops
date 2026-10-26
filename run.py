"""Единая точка запуска пайплайна.

  python run.py download                               — скачать данные из API Всемирного банка (шаг 1)
  python run.py panel                                  — собрать панель «страна × год» (шаг 2)
  python run.py split                                  — разбиение по годам на исходную часть и порции (шаг 3)
  python run.py eda                                    — разведочный анализ (шаг 4)
  python run.py check --batch data/incoming/batch_01.csv — проверка качества порции (шаг 5)
  python run.py all                                    — всё по порядку
"""
import sys

from src.config import load_params


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # русский текст в консоли Windows
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "download":
        from src.data.download_wb import main as run
        run(rest)
    elif cmd == "panel":
        from src.data.build_panel import main as run
        run()
    elif cmd == "split":
        from src.data.split_data import main as run
        run()
    elif cmd == "eda":
        from src.eda.eda import main as run
        run()
    elif cmd == "check":
        from src.data.check_quality import main as run
        return run(rest)
    elif cmd == "all":
        from src.data import build_panel, check_quality, download_wb, split_data
        from src.eda import eda
        download_wb.main(rest)
        build_panel.main()
        split_data.main()
        eda.main()
        for batch in sorted(load_params()["paths"]["incoming_dir"].glob("batch_*.csv")):
            check_quality.main(["--batch", str(batch)])
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
