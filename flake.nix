{
  description = "Sculta — pure-Rust headless 3D polyhedral modeling engine, CLI, MCP server, and CAD tools";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      forAllSystems = f:
        nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
      cargoToml = builtins.fromTOML (builtins.readFile ./Cargo.toml);
      version = cargoToml.workspace.package.version;
    in
    {
      packages = forAllSystems (pkgs:
        let
          common = {
            inherit version;
            src = self;
            cargoLock.lockFile = ./Cargo.lock;
            doCheck = false;
            meta = with pkgs.lib; {
              description = "Headless pure-Rust 3D polyhedral modeling engine for AI agents";
              homepage = "https://github.com/wrong-nebula/sculta";
              license = licenses.gpl3Plus;
              mainProgram = "sculta";
            };
          };
          sculta = pkgs.rustPlatform.buildRustPackage (common // {
            pname = "sculta";
            cargoBuildFlags = [ "-p" "sculta-cli" "-p" "sculta-mcp" ];
          });
          sculta-cad = pkgs.rustPlatform.buildRustPackage (common // {
            pname = "sculta-cad";
            cargoBuildFlags = [ "-p" "sculta-cad" ];
            meta = common.meta // { mainProgram = "sculta-cad"; };
          });
          sculta-server = pkgs.rustPlatform.buildRustPackage (common // {
            pname = "sculta-server";
            cargoBuildFlags = [ "-p" "sculta-server" ];
            meta = common.meta // { mainProgram = "sculta-server"; };
          });
        in
        {
          default = sculta;
          inherit sculta sculta-cad sculta-server;
        });

      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = with pkgs; [
            cargo
            rustc
            clippy
            rustfmt
            nodejs_22
            binaryen
            python3
          ];
        };
      });
    };
}
