{
  description = "Master's thesis — reproducible LaTeX build (latexmk + biber + bib2gls)";

  # nixos-26.05 ships TeX Live 2026, matching the engine used on the author's
  # macOS system, so `nix build` and a native `latexmk` produce the same PDF.
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";

  outputs =
    { nixpkgs, ... }:
    let
      # Build on macOS (Apple Silicon / Intel) and Linux — the latter includes
      # WSL2 on Windows, which is x86_64-linux. genAttrs keeps this multi-system
      # without pulling in flake-utils.
      systems = [
        "aarch64-darwin"
        "x86_64-darwin"
        "x86_64-linux"
        "aarch64-linux"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});

      # The exact TeX Live subset the thesis needs. scheme-medium is the common
      # base (tools, graphics, psnfss, caption/subcaption, setspace, fancyhdr,
      # booktabs … are all already in it). The explicit extras are the packages
      # \usepackage'd in thesis.tex / Thesis.cls that scheme-medium does not carry,
      # plus the two backends the build shells out to: bib2gls (abbreviations list,
      # a Java program) and biber (IEEE bibliography).
      texFor =
        pkgs:
        pkgs.texlive.combine {
          inherit (pkgs.texlive)
            scheme-medium
            latexmk
            biber
            bib2gls
            glossaries
            glossaries-extra
            mfirstuc
            geometry # page-margin setup in Thesis.cls (replaces the unmaintained vmargin)
            tabularray # modern table package (replaces deprecated tabu)
            ninecolors # tabularray dependency
            cleveref # smart cross-references (\cref)
            enumitem # list spacing control ([nosep] for the Contributions list)
            xurl # break long URLs anywhere (avoids margin overflow)
            fontspec # OpenType font loading on LuaLaTeX
            luaotfload # LuaTeX OpenType font loader (fontspec backend)
            transparent
            tex-gyre # provides TeX Gyre Pagella as an OpenType font (loaded via fontspec)
            pgf # tikz
            titlesec
            microtype
            footmisc
            csquotes
            etoolbox
            multirow
            biblatex
            biblatex-ieee # the IEEE citation/bibliography style (style=ieee)
            threeparttable
            ;
        };

      # latexmk + the whole TeX toolchain, plus a JRE that bib2gls (Java) needs.
      # This is what replaces the old hard-coded Homebrew openjdk path in .latexmkrc.
      toolchainFor = pkgs: [
        (texFor pkgs)
        pkgs.jre
      ];
    in
    {
      # `nix develop` — a shell with the pinned toolchain on PATH. Build as usual
      # from the LaTeX dir:  cd thesis && latexmk thesis.tex
      # (.latexmkrc selects LuaLaTeX; no engine flag needed.)
      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell { packages = toolchainFor pkgs; };
      });

      # `nix build` — hermetic, reproducible PDF in ./result. Reuses the committed
      # thesis/.latexmkrc unchanged (it registers the bib2gls custom dependency).
      packages = forAllSystems (pkgs: {
        default = pkgs.stdenvNoCC.mkDerivation {
          name = "thesis-pdf";
          src = ./thesis;
          nativeBuildInputs = toolchainFor pkgs;
          buildPhase = ''
            runHook preBuild
            export HOME=$TMPDIR
            # The Eigenständigkeitserklärung uses \today, so the PDF embeds the build
            # date and is not byte-reproducible across days; body content is otherwise
            # deterministic and identical to a native TeX Live build. (.latexmkrc strips
            # SOURCE_DATE_EPOCH so \today is the real date, not the 1980-01-01 epoch.)
            # To freeze it for a final submission artifact, hardcode the date in
            # front/statement.tex.
            # Engine (LuaLaTeX) is selected by .latexmkrc; no flag needed.
            latexmk -interaction=nonstopmode thesis.tex
            runHook postBuild
          '';
          installPhase = ''
            runHook preInstall
            install -Dm644 out/thesis.pdf $out/Abschlussarbeit.pdf
            runHook postInstall
          '';
        };
      });
    };
}
