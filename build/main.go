// SPDX-License-Identifier: AGPL-3.0-or-later
package main

import (
	"archive/zip"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
)

var payloadSize string
var checksum string

func unpack(dst string) error {
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	f, err := os.Open(exe)
	if err != nil {
		return err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return err
	}
	n, err := strconv.ParseInt(payloadSize, 10, 64)
	if err != nil || n <= 0 || n > st.Size() {
		return errors.New("程序文件不完整，请重新下载。")
	}
	r := io.NewSectionReader(f, st.Size()-n, n)
	hash := sha256.New()
	if _, err := io.Copy(hash, r); err != nil {
		return err
	}
	if fmt.Sprintf("%x", hash.Sum(nil)) != checksum {
		return errors.New("内置资源校验失败，请重新下载。")
	}
	z, err := zip.NewReader(r, n)
	if err != nil {
		return err
	}
	for _, p := range z.File {
		name := filepath.FromSlash(p.Name)
		if !filepath.IsLocal(name) || !p.Mode().IsRegular() {
			return errors.New("资源路径无效")
		}
		path := filepath.Join(dst, name)
		if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
			return err
		}
		in, err := p.Open()
		if err != nil {
			return err
		}
		out, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
		if err != nil {
			in.Close()
			return err
		}
		_, err = io.Copy(out, in)
		in.Close()
		ce := out.Close()
		if err != nil {
			return err
		}
		if ce != nil {
			return ce
		}
	}
	return nil
}
func run() error {
	if len(os.Args) == 3 && os.Args[1] == "--extract" {
		if err := os.Mkdir(os.Args[2], 0700); err != nil {
			return err
		}
		return unpack(os.Args[2])
	}
	root, err := os.MkdirTemp("", "OrchestraDesk-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(root)
	if err = unpack(root); err != nil {
		return err
	}
	args := []string{"-B", "-X", "utf8", filepath.Join(root, "app.py")}
	if len(os.Args) > 1 {
		if path, e := filepath.Abs(os.Args[1]); e == nil {
			args = append(args, path)
		}
	}
	c := exec.Command(filepath.Join(root, "python.exe"), args...)
	c.Dir = root
	configure(c)
	out, err := c.CombinedOutput()
	if err != nil {
		if len(out) > 2500 {
			out = out[len(out)-2500:]
		}
		return fmt.Errorf("%w\n%s", err, out)
	}
	return nil
}
func main() {
	if err := run(); err != nil {
		showError("无法启动交响乐分轨。请确认临时目录有足够空间。\n\n" + err.Error())
		os.Exit(1)
	}
}
