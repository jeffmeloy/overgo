package repoanalysis

import (
	"fmt"
	"go/ast"
	"path"
	"slices"
	"strings"

	"overgo/internal/gosyntax"
)

// EntryAuthorityDomain names one established production entry authority the
// permanent architecture ratchet protects.
type EntryAuthorityDomain string

const (
	// EntryAuthorityStorage guards the canonical journal layout owned by internal/overgodb.
	EntryAuthorityStorage EntryAuthorityDomain = "storage"
	// EntryAuthorityTool guards tool-manual entry owned by internal/agenttool registration.
	EntryAuthorityTool EntryAuthorityDomain = "tool"
	// EntryAuthorityPromotion guards the activation alias namespace owned by internal/modelrecipe.
	EntryAuthorityPromotion EntryAuthorityDomain = "promotion"
	// EntryAuthorityGoOnly guards Go-only runtime authority: no plugin loading,
	// dynamic libraries outside OS-ABI owners, runtime scripts, or harness
	// configuration discovery.
	EntryAuthorityGoOnly EntryAuthorityDomain = "go-only"
	// EntryAuthorityModel guards model-prototype admission owned by internal/modelrecipe.
	EntryAuthorityModel EntryAuthorityDomain = "model"
	// EntryAuthorityRouting guards routing-decision construction owned by internal/modelrecipe.
	EntryAuthorityRouting EntryAuthorityDomain = "routing"
	// EntryAuthorityEfficiency guards efficiency-trace construction owned by internal/runrecord.
	EntryAuthorityEfficiency EntryAuthorityDomain = "efficiency"
)

// EntryAuthorityRule binds one domain's bypass detection to its single owner.
// Exceptions grandfather the production files still holding a direct site,
// each with the reason and the work that retires it. The list only shrinks: a
// new bypass site anywhere else refuses, and a stale entry whose sites are
// gone refuses too, so every boundary ratchets toward its one owner. Retire
// names the only condition under which the rule itself may be deleted.
type EntryAuthorityRule struct {
	Domain     EntryAuthorityDomain
	Owner      string
	OwnerPaths []string
	Exceptions map[string]string
	Detect     func(file *ast.File) int
	Retire     string
}

// EntryAuthorityDomainReport measures one applied rule.
type EntryAuthorityDomainReport struct {
	Domain          EntryAuthorityDomain `json:"domain"`
	ProductionFiles int                  `json:"production_files"`
	BypassSites     int                  `json:"bypass_sites"`
	ExceptionFiles  int                  `json:"exception_files"`
}

// EntryAuthorityReport summarizes the complete architecture ratchet pass.
type EntryAuthorityReport struct {
	Domains []EntryAuthorityDomainReport `json:"domains"`
}

func selectorSites(file *ast.File, match func(*ast.SelectorExpr) bool) int {
	sites := 0
	ast.Inspect(file, func(node ast.Node) bool {
		if selector, ok := node.(*ast.SelectorExpr); ok && match(selector) {
			sites++
		}
		return true
	})
	return sites
}

func selectorIs(selector *ast.SelectorExpr, base, name string) bool {
	identifier, ok := selector.X.(*ast.Ident)
	return ok && identifier.Name == base && selector.Sel.Name == name
}

func compositeSites(file *ast.File, base, name string) int {
	sites := 0
	ast.Inspect(file, func(node ast.Node) bool {
		composite, ok := node.(*ast.CompositeLit)
		if !ok {
			return true
		}
		if selector, ok := composite.Type.(*ast.SelectorExpr); ok && selectorIs(selector, base, name) {
			sites++
		}
		return true
	})
	return sites
}

// nonEmptyCompositeSites counts only populated composite literals that do
// not immediately enter the owner package's own API: a zero value returned
// on an error path constructs no document, and a literal passed directly to
// the owner's constructor routes through the door it guards.
func nonEmptyCompositeSites(file *ast.File, base, name string) int {
	admitted := map[*ast.CompositeLit]bool{}
	ast.Inspect(file, func(node ast.Node) bool {
		call, ok := node.(*ast.CallExpr)
		if !ok {
			return true
		}
		selector, ok := call.Fun.(*ast.SelectorExpr)
		if !ok {
			return true
		}
		if identifier, ok := selector.X.(*ast.Ident); !ok || identifier.Name != base {
			return true
		}
		for _, argument := range call.Args {
			if composite, ok := argument.(*ast.CompositeLit); ok {
				admitted[composite] = true
			}
		}
		return true
	})
	sites := 0
	ast.Inspect(file, func(node ast.Node) bool {
		composite, ok := node.(*ast.CompositeLit)
		if !ok || len(composite.Elts) == 0 || admitted[composite] {
			return true
		}
		if selector, ok := composite.Type.(*ast.SelectorExpr); ok && selectorIs(selector, base, name) {
			sites++
		}
		return true
	})
	return sites
}

func literalSites(file *ast.File, fragment string) int {
	sites := 0
	ast.Inspect(file, func(node ast.Node) bool {
		if literal, ok := node.(*ast.BasicLit); ok && strings.Contains(literal.Value, fragment) {
			sites++
		}
		return true
	})
	return sites
}

// embeddedInterpreterImport reports imports that would embed a script
// interpreter in the runtime — the door the Go-only authority closes for
// scripts that never touch the filesystem.
func embeddedInterpreterImport(importPath string) bool {
	for _, fragment := range []string{
		"github.com/dop251/goja", "go.starlark.net", "github.com/robertkrimen/otto",
		"github.com/yuin/gopher-lua", "github.com/traefik/yaegi", "github.com/d5/tengo",
	} {
		if strings.Contains(importPath, fragment) {
			return true
		}
	}
	return false
}

func underAny(filePath string, prefixes []string) bool {
	directory := path.Dir(filePath)
	for _, prefix := range prefixes {
		if directory == prefix || strings.HasPrefix(directory+"/", prefix+"/") {
			return true
		}
	}
	return false
}

// EntryAuthorityRules owns the permanent architecture policy. It runs only as
// this package's tests: over the live tree, and per domain independently.
func EntryAuthorityRules() []EntryAuthorityRule {
	return []EntryAuthorityRule{
		{
			Domain:     EntryAuthorityStorage,
			Owner:      "internal/overgodb owns the canonical journal layout; recovery replays through its reader",
			OwnerPaths: []string{"internal/overgodb"},
			Exceptions: map[string]string{},
			Detect: func(file *ast.File) int {
				return literalSites(file, "overgodb.log")
			},
			Retire: "internal/overgodb stops owning a journal file layout",
		},
		{
			Domain:     EntryAuthorityTool,
			Owner:      "internal/agenttool owns tool manuals; manuals enter through registration and resolve from the store catalog",
			OwnerPaths: []string{"internal/agenttool"},
			Exceptions: map[string]string{},
			Detect: func(file *ast.File) int {
				return compositeSites(file, "agenttool", "Manual")
			},
			Retire: "internal/agenttool stops owning the registered tool catalog",
		},
		{
			Domain:     EntryAuthorityPromotion,
			Owner:      "internal/modelrecipe owns capability activation; the recipe.active alias namespace changes only through its lifecycle",
			OwnerPaths: []string{"internal/modelrecipe"},
			Exceptions: map[string]string{},
			Detect: func(file *ast.File) int {
				return literalSites(file, "recipe.active.")
			},
			Retire: "internal/modelrecipe stops owning capability activation aliases",
		},
		{
			Domain:     EntryAuthorityModel,
			Owner:      "internal/modelrecipe owns model-prototype admission; prototypes enter through its constructor and lifecycle",
			OwnerPaths: []string{"internal/modelrecipe"},
			Exceptions: map[string]string{},
			Detect: func(file *ast.File) int {
				return nonEmptyCompositeSites(file, "modelrecipe", "ModelPrototype")
			},
			Retire: "internal/modelrecipe stops owning model-prototype admission",
		},
		{
			Domain:     EntryAuthorityRouting,
			Owner:      "internal/modelrecipe owns recipe-routing decisions and internal/runrecord owns intent-routing decisions; selections enter through their constructors over admitted evidence",
			OwnerPaths: []string{"internal/modelrecipe", "internal/runrecord"},
			Exceptions: map[string]string{},
			Detect: func(file *ast.File) int {
				return nonEmptyCompositeSites(file, "modelrecipe", "RecipeRoutingDecision") +
					nonEmptyCompositeSites(file, "runrecord", "RoutingDecision")
			},
			Retire: "internal/modelrecipe stops owning routing decisions",
		},
		{
			Domain:     EntryAuthorityEfficiency,
			Owner:      "internal/runrecord owns efficiency traces; interaction-efficiency claims enter through its constructor and judgment",
			OwnerPaths: []string{"internal/runrecord"},
			Exceptions: map[string]string{},
			Detect: func(file *ast.File) int {
				return nonEmptyCompositeSites(file, "runrecord", "EfficiencyTrace")
			},
			Retire: "internal/runrecord stops owning efficiency traces",
		},
		{
			Domain: EntryAuthorityGoOnly,
			Owner:  "compiled Go registrations are the only runtime authority: no Go plugin loading, no embedded script interpreters, no dynamic library loading outside the enumerated OS-ABI owners, no runtime script invocation, and no harness-configuration discovery outside the protection guard",
			Exceptions: map[string]string{
				"internal/cuda/driver/commit_windows.go":             "OS-ABI owner: reads Windows commit charge via kernel32 GlobalMemoryStatusEx",
				"internal/cuda/dynlib/dynlib_windows.go":             "OS-ABI owner: loads CUDA, cuBLAS, and cuDNN libraries through the Windows ABI",
				"internal/fsatomic/replace_windows.go":               "OS-ABI owner: kernel32 MoveFileExW for durable atomic replace; ntdll lists the processes holding a file",
				"internal/hostexpert/cores_windows.go":               "OS-ABI owner: kernel32 processor topology and thread group affinity for the expert pool's pinned workers",
				"internal/landing/space_windows.go":                  "OS-ABI owner: kernel32 GetDiskFreeSpaceExW for the free-space floor of a commit's checks",
				"internal/processcontrol/supervisor_windows.go":      "OS-ABI owner: kernel32 job objects for process-tree supervision; ntdll resumes the child once it is contained",
				"internal/processcontrol/resource_shared_windows.go": "OS-ABI owner: shell32 resolves the machine-wide resource admission directory",
				"internal/processlock/lock_windows.go":               "OS-ABI owner: kernel32 LockFileEx for the exclusive process lock",
				"internal/processmeasure/peak_windows.go":            "OS-ABI owner: psapi peak-memory measurement",
				"internal/protection/protection.go":                  "protection guard names the harness configuration directory, and its tests verify the hook configuration; it grants no capability from it",
				"internal/trainingprogram/ctcoracle/main.go":         "offline CTC golden-fixture generator: runs an explicitly selected Python interpreter on demand; never linked into runtime or gate commands",
			},
			Detect: func(file *ast.File) int {
				sites := 0
				source := productionAuthoritySource{Imports: map[string]string{}}
				for _, spec := range file.Imports {
					if spec.Path == nil {
						continue
					}
					if spec.Path.Value == `"plugin"` || embeddedInterpreterImport(spec.Path.Value) {
						sites++
					}
					if imported, ok := stringLiteral(spec.Path); ok {
						alias := path.Base(imported)
						if spec.Name != nil {
							alias = spec.Name.Name
						}
						source.Imports[alias] = imported
					}
				}
				sites += selectorSites(file, func(selector *ast.SelectorExpr) bool {
					name := selector.Sel.Name
					return name == "NewLazyDLL" || strings.HasPrefix(name, "LoadLibrary")
				})
				scriptBindings := map[string]bool{}
				ast.Inspect(file, func(node ast.Node) bool {
					switch typed := node.(type) {
					case *ast.ValueSpec:
						for index, name := range typed.Names {
							if index < len(typed.Values) && exprNamesScriptOrPython(typed.Values[index], nil) {
								scriptBindings[name.Name] = true
							}
						}
					case *ast.AssignStmt:
						for index, lhs := range typed.Lhs {
							if ident, ok := lhs.(*ast.Ident); ok && index < len(typed.Rhs) && exprNamesScriptOrPython(typed.Rhs[index], scriptBindings) {
								scriptBindings[ident.Name] = true
							}
						}
					}
					return true
				})
				ast.Inspect(file, func(node ast.Node) bool {
					if call, ok := node.(*ast.CallExpr); ok && authorityCallFromImport(source, call.Fun, "os/exec", "Command", "CommandContext") {
						for _, argument := range call.Args {
							if exprNamesScriptOrPython(argument, scriptBindings) {
								sites++
							}
						}
					}
					if lit, ok := node.(*ast.CompositeLit); ok && compositeTypeFromImport(source, lit.Type, "overgo/internal/processcontrol", "Command") {
						for _, elt := range lit.Elts {
							kv, ok := elt.(*ast.KeyValueExpr)
							if !ok {
								continue
							}
							key, ok := kv.Key.(*ast.Ident)
							if !ok || (key.Name != "Path" && key.Name != "Args") {
								continue
							}
							if exprNamesScriptOrPython(kv.Value, scriptBindings) {
								sites++
							}
						}
					}
					literal, ok := node.(*ast.BasicLit)
					if !ok {
						return true
					}
					value, valid := stringLiteral(literal)
					// Naming a Python file as data (e.g. locating an external install's main.py) is not a run;
					// only executing Python or a script path, or referencing shell/harness files, is refused.
					if valid && (strings.Contains(value, ".claude/") || nonPythonScriptSuffix(value) && value != path.Ext(value)) {
						sites++
					}
					return true
				})
				return sites
			},
			Retire: "the runtime stops being Go-only by an explicit reviewed architecture decision",
		},
	}
}

func scriptEntrySuffix(value string) bool {
	return slices.Contains([]string{".sh", ".ps1", ".bat", ".py"}, strings.ToLower(path.Ext(value)))
}

func nonPythonScriptSuffix(value string) bool {
	return slices.Contains([]string{".sh", ".ps1", ".bat"}, strings.ToLower(path.Ext(value)))
}

func isPythonExecutable(value string) bool {
	base := strings.ToLower(path.Base(strings.ReplaceAll(strings.TrimSpace(value), "\\", "/")))
	if base == "" || base == "." || base == "/" {
		return false
	}
	base = strings.TrimSuffix(base, ".exe")
	return base == "python" || base == "python3" || base == "py" || strings.HasPrefix(base, "python3.")
}

func exprNamesScriptOrPython(expr ast.Expr, bindings map[string]bool) bool {
	found := false
	ast.Inspect(expr, func(part ast.Node) bool {
		if found {
			return false
		}
		switch typed := part.(type) {
		case *ast.BasicLit:
			if value, valid := stringLiteral(typed); valid && (scriptEntrySuffix(value) || isPythonExecutable(value)) {
				found = true
				return false
			}
		case *ast.Ident:
			if bindings != nil && bindings[typed.Name] {
				found = true
				return false
			}
		}
		return true
	})
	return found
}

func compositeTypeFromImport(source productionAuthoritySource, expr ast.Expr, importPath, typeName string) bool {
	sel, ok := expr.(*ast.SelectorExpr)
	if !ok || sel.Sel.Name != typeName {
		return false
	}
	ident, ok := sel.X.(*ast.Ident)
	return ok && source.Imports[ident.Name] == importPath
}

// EntryAuthorityRuleFor returns one domain's rule from the single policy
// table, so a protected package can exercise exactly its own boundary.
func EntryAuthorityRuleFor(domain EntryAuthorityDomain) (EntryAuthorityRule, bool) {
	for _, rule := range EntryAuthorityRules() {
		if rule.Domain == domain {
			return rule, true
		}
	}
	return EntryAuthorityRule{}, false
}

// ValidateEntryAuthorities applies every rule in the single policy table to
// the complete production source inventory and refuses any bypass around an
// established authority, and any stale grandfathered exception.
func ValidateEntryAuthorities(
	snapshot gosyntax.Snapshot,
	rules []EntryAuthorityRule,
) (EntryAuthorityReport, error) {
	report := EntryAuthorityReport{}
	for _, rule := range rules {
		domain, err := validateEntryAuthorityRule(snapshot, rule)
		if err != nil {
			return EntryAuthorityReport{}, err
		}
		report.Domains = append(report.Domains, domain)
	}
	slices.SortFunc(report.Domains, func(left, right EntryAuthorityDomainReport) int {
		return strings.Compare(string(left.Domain), string(right.Domain))
	})
	return report, nil
}

func validateEntryAuthorityRule(
	snapshot gosyntax.Snapshot,
	rule EntryAuthorityRule,
) (EntryAuthorityDomainReport, error) {
	if rule.Domain == "" || rule.Owner == "" || rule.Detect == nil || rule.Retire == "" {
		return EntryAuthorityDomainReport{}, fmt.Errorf("entry authority: rule %q is incomplete", rule.Domain)
	}
	domain := EntryAuthorityDomainReport{Domain: rule.Domain}
	found := map[string]int{}
	for _, file := range snapshot.Files {
		filePath := path.Clean(strings.ReplaceAll(file.Path, "\\", "/"))
		if file.Test || underAny(filePath, rule.OwnerPaths) {
			continue
		}
		domain.ProductionFiles++
		syntax, err := file.Syntax()
		if err != nil {
			return EntryAuthorityDomainReport{}, fmt.Errorf("entry authority %s: parse %s: %w", rule.Domain, filePath, err)
		}
		sites := rule.Detect(syntax)
		if sites == 0 {
			continue
		}
		if _, grandfathered := rule.Exceptions[filePath]; !grandfathered {
			return EntryAuthorityDomainReport{}, fmt.Errorf(
				"entry authority %s: %s bypasses the owner (%s); route through it or record a reviewed exception",
				rule.Domain, filePath, rule.Owner,
			)
		}
		found[filePath] += sites
		domain.BypassSites += sites
	}
	for exception := range rule.Exceptions {
		if found[exception] == 0 {
			return EntryAuthorityDomainReport{}, fmt.Errorf(
				"entry authority %s: exception %s no longer holds a direct site; delete its entry",
				rule.Domain, exception,
			)
		}
	}
	domain.ExceptionFiles = len(found)
	return domain, nil
}
