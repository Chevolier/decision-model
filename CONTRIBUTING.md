# Contributing Guidelines

Thank you for your interest in contributing to this project. Whether it's a bug report, a fix, new results or
documentation, we welcome contributions from the community.

Please read this document before submitting an issue or a pull request, so that we have all the information we
need to respond.

## Reporting bugs and feature requests

Use the GitHub issue tracker. Check existing open and recently closed issues first. Please include:

- a reproducible test case or a series of steps;
- the version of the code (commit) and the image tags you used;
- any modifications you made that are relevant to the bug;
- anything unusual about your environment or deployment (instance type, region, AMI).

## Contributing via pull requests

Before sending a pull request, please make sure that:

1. you are working against the latest source on the default branch;
2. you checked open and recently merged pull requests, to avoid duplicate work;
3. you opened an issue to discuss any significant work.

Then:

1. Fork the repository and make your change, focused on one topic. Reformatting unrelated code makes review harder.
2. Run the tests: `python3 -m pytest -q tests` (the ms-swift tests need `scripts/fetch_ms_swift.sh` and the
   training image; see the test files).
3. Changes to ms-swift go into `patches/ms-swift-5c7f3ae.patch`: edit `ms-swift/` after `scripts/fetch_ms_swift.sh`
   and regenerate the patch with `git -C ms-swift diff > patches/ms-swift-5c7f3ae.patch`.
4. Do not commit credentials, account IDs, internal host names, data sets or model weights.
5. Use clear commit messages and send the pull request.

## Finding contributions to work on

Issues labeled "help wanted" are a good place to start.

## Code of Conduct

This project has adopted the [Amazon Open Source Code of Conduct](https://aws.github.io/code-of-conduct).
For more information see the [Code of Conduct FAQ](https://aws.github.io/code-of-conduct-faq) or contact
opensource-codeofconduct@amazon.com with any additional questions or comments.

## Security issue notifications

If you discover a potential security issue in this project, please notify AWS/Amazon Security via the
[vulnerability reporting page](http://aws.amazon.com/security/vulnerability-reporting/). Please do **not** create a
public GitHub issue.

## Licensing

See the [LICENSE](LICENSE) file for this project's licensing, and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
for the third-party code and dependencies. We will ask you to confirm the licensing of your contribution.
