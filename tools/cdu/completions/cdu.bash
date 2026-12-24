_cdu() {
    local cur prev opts
    COMPREPLY=()
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    opts="--top --json --by-ext --flat --tree -d --max-depth --min-bytes -a --apparent --paths-only -0 --print0 -j --threads -E --exclude --exclude-caches --exclude-kernfs -x --one-file-system -o --export-json -f --import-file -r --read-only --no-tui --si -s --summarize -c --total -H --dereference-args -L --dereference -P --no-dereference -S --separate-dirs --inodes --time -l --count-links -b -k -m -B --block-size -h --human-readable -t --threshold --sort -V --version --help"

    case "$prev" in
        -o|--export-json|-f|--import-file)
            COMPREPLY=( $(compgen -f -- "$cur") )
            return 0
            ;;
        --sort)
            COMPREPLY=( $(compgen -W "size name count" -- "$cur") )
            return 0
            ;;
    esac

    if [[ "$cur" == -* ]]; then
        COMPREPLY=( $(compgen -W "$opts" -- "$cur") )
    else
        COMPREPLY=( $(compgen -f -- "$cur") )
    fi
}
complete -F _cdu cdu
