package guard

import "testing"

// TestTheGuardRefusesARawPushAndSecuritySettings holds two rules session memory held alone to the guard: a push goes
// only through the owner's command, which fast-forwards origin's main, so a raw git push is refused however its options
// are spelled, and fetching or pulling passes; and no session changes the machine's security settings, so a firewall
// disabled, reset or flushed, SELinux left permissive and a security service stopped are refused, while reading them,
// and stopping an unrelated service, pass.
func TestTheGuardRefusesARawPushAndSecuritySettings(t *testing.T) {
	t.Parallel()
	verdicts(t, map[string]bool{
		"git push origin master:main": true,
		"GCM_INTERACTIVE=Never git -c credential.helper=manager push origin 404b66d4d:refs/heads/main": true,
		"cd repo && git push --force origin HEAD":                                                      true,
		"go run ./cmd/loop -push ad389b059 -confirm-push":                                              false,
		"git fetch origin main":                                                                        false,
		"git pull --ff-only":                                                                           false,
		"ufw disable":                                                                                  true,
		"nft flush ruleset":                                                                            true,
		"iptables -F":                                                                                  true,
		"setenforce 0":                                                                                 true,
		"systemctl stop firewalld":                                                                     true,
		"systemctl mask apparmor.service":                                                              true,
		"ufw status":                                                                                   false,
		"systemctl status firewalld":                                                                   false,
		"systemctl stop overgo-land.service":                                                           false,
	})
}
