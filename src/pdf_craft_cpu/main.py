from pdf_craft_cpu.patch import apply_cpu_patches

apply_cpu_patches()


def main():
    from pdf_craft_cpu.cli import run

    run()


if __name__ == "__main__":
    main()
